/**
* This file is part of ORB-SLAM3
*
* Copyright (C) 2017-2021 Carlos Campos, Richard Elvira, Juan J. Gómez Rodríguez, José M.M. Montiel and Juan D. Tardós, University of Zaragoza.
* Copyright (C) 2014-2016 Raúl Mur-Artal, José M.M. Montiel and Juan D. Tardós, University of Zaragoza.
*
* ORB-SLAM3 is free software: you can redistribute it and/or modify it under the terms of the GNU General Public
* License as published by the Free Software Foundation, either version 3 of the License, or
* (at your option) any later version.
*
* ORB-SLAM3 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even
* the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
* GNU General Public License for more details.
*
* You should have received a copy of the GNU General Public License along with ORB-SLAM3.
* If not, see <http://www.gnu.org/licenses/>.
*/


#include<iostream>
#include<algorithm>
#include<fstream>
#include<chrono>

#include<ros/ros.h>
#include <cv_bridge/cv_bridge.h>
#include <message_filters/subscriber.h>
#include <message_filters/time_synchronizer.h>
#include <message_filters/sync_policies/approximate_time.h>

#include<opencv2/core/core.hpp>

#include"../../../include/System.h"

#include <geometry_msgs/PoseStamped.h>
#include<sensor_msgs/Imu.h>

#include <iomanip> // For setprecision

using namespace std;

class ImuGrabber
{
public:
    ImuGrabber(){};
    void GrabImu(const sensor_msgs::ImuConstPtr &imu_msg);
    float get_last_rot_speed();
    sensor_msgs::ImuConstPtr imuBuf;
    std::mutex mBufMutex;
};


void ImuGrabber::GrabImu(const sensor_msgs::ImuConstPtr &imu_msg)
{
  mBufMutex.lock();
  imuBuf = imu_msg;
  mBufMutex.unlock();
  return;
}


float ImuGrabber::get_last_rot_speed()
{
  mBufMutex.lock();
  float accel_x = abs(imuBuf->angular_velocity.x);
  mBufMutex.unlock();
  return accel_x;
}


class ImageGrabber
{
public:
    ImageGrabber(ORB_SLAM3::System* pSLAM, ros::Publisher &pose_pub, ImuGrabber *pImuGb):mpSLAM(pSLAM), pose_pub(pose_pub),mpImuGb(pImuGb){}

    void GrabStereo(const sensor_msgs::ImageConstPtr& msgLeft,const sensor_msgs::ImageConstPtr& msgRight);

    ORB_SLAM3::System* mpSLAM;

    ros::Publisher &pose_pub;

    Eigen::Vector3f prevPose;
    float prevAngle=0.0;
    
    double prevTime = 0;
    int curent_stamp=0;

    ImuGrabber *mpImuGb;

    std::queue<float> speed_buffer;
    int speed_filter_size = 30;
    float filtered_speed;
    float acceleration_threshold = 1.0;
    void updateSpeedFilter(float new_speed);


};

void ImageGrabber::updateSpeedFilter(float new_speed)
{
    float acceleration = std::abs(new_speed - filtered_speed);
    if (acceleration > acceleration_threshold)
    {
        return; // Ignore the new speed
    }

    if (speed_buffer.size() >= speed_filter_size)
    {
        speed_buffer.pop();
    }
    speed_buffer.push(new_speed);

    // Compute the moving average
    float sum = 0.0;
    std::queue<float> temp = speed_buffer;
    while (!temp.empty())
    {
        sum += temp.front();
        temp.pop();
    }
    filtered_speed = sum / speed_buffer.size();
}


int main(int argc, char **argv)
{
    ros::init(argc, argv, "RGBD");
    ros::NodeHandle n("~");


    ros::start();
    bool bViewer = false;

    if(argc != 4)
    {
        cerr << endl << "Usage: rosrun ORB_SLAM3 Stereo path_to_vocabulary path_to_settings use_UI" << endl;
        ros::shutdown();
        return 1;
    }    

    std::string sbViewer(argv[3]);
    bViewer = (sbViewer == "true");

    // Create SLAM system. It initializes all system threads and gets ready to process frames.
    ORB_SLAM3::System SLAM(argv[1],argv[2],ORB_SLAM3::System::STEREO,bViewer);


    ros::Publisher pose_pub = n.advertise<geometry_msgs::PoseStamped>("/orbslam/pose", 10);
    ros::NodeHandle nh;

    ImuGrabber imugb;
    ros::Subscriber sub_imu = nh.subscribe("/camera/imu", 1000, &ImuGrabber::GrabImu, &imugb); 

    ImageGrabber igb(&SLAM,pose_pub,&imugb);

    message_filters::Subscriber<sensor_msgs::Image> left_sub(nh,  "/camera/fisheye1/image_raw", 1);
    message_filters::Subscriber<sensor_msgs::Image> right_sub(nh, "/camera/fisheye2/image_raw", 1);


    typedef message_filters::sync_policies::ApproximateTime<sensor_msgs::Image, sensor_msgs::Image> sync_pol;
    message_filters::Synchronizer<sync_pol> sync(sync_pol(10), left_sub,right_sub);
    sync.registerCallback(boost::bind(&ImageGrabber::GrabStereo,&igb,_1,_2));

    ros::spin();

    // Stop all threads
    SLAM.Shutdown();

    ros::shutdown();

    return 0;
}


void ImageGrabber::GrabStereo(const sensor_msgs::ImageConstPtr& msgLeft,const sensor_msgs::ImageConstPtr& msgRight)
{

    try{
        // Copy the ros image message to cv::Mat.
        cv_bridge::CvImageConstPtr cv_ptrLeft;
        try
        {
            cv_ptrLeft = cv_bridge::toCvShare(msgLeft);
        }
        catch (cv_bridge::Exception& e)
        {
            ROS_ERROR("cv_bridge exception: %s", e.what());
            return;
        }

        cv_bridge::CvImageConstPtr cv_ptrRight;
        try
        {
            cv_ptrRight = cv_bridge::toCvShare(msgRight);
        }
        catch (cv_bridge::Exception& e)
        {
            ROS_ERROR("cv_bridge exception: %s", e.what());
            return;
        }


        Eigen::Vector3f pose;
        Eigen::Vector3f rota;

        double tImLeft  = cv_ptrLeft->header.stamp.toSec();
        double tImRight = cv_ptrRight->header.stamp.toSec();

        if(tImLeft != tImRight)
        {
            cout<<tImLeft<<"  vs " << tImRight << endl;
            exit(0);
        }

        Sophus::SE3f res  = mpSLAM->TrackStereo(cv_ptrLeft->image,cv_ptrRight->image,tImLeft).inverse();
        curent_stamp++;
    
        if(true)//curent_stamp%30 == 0)
        {
            pose = res.translation();
            Eigen::Matrix3f test = res.so3().matrix();

            Eigen::Vector3f euler_zyx = test.eulerAngles(2, 1, 0); // ZYX order
            float angle_ = abs(euler_zyx.transpose()[0]);
            if(angle_ > 1)
            {
                angle_-=3.14159265359;
            }



            // Publish pose
            geometry_msgs::PoseStamped pose_msg;
            pose_msg.header.stamp = ros::Time::now();
            pose_msg.header.frame_id = "map"; // or "world", depending on your coordinate system
            // Extract translation and rotation from pose
            pose_msg.pose.position.x = pose.x();
            pose_msg.pose.position.y = pose.y();
            pose_msg.pose.position.z = pose.z();

            double deltaTime = tImLeft - prevTime;
            if(deltaTime > 0)
            {
                float deltaX = pose.x() - prevPose.x();
                float deltaY = pose.y() - prevPose.y();
                float deltaZ = pose.z() - prevPose.z();
                float deltaA = angle_-prevAngle;


                float raw_speed =  (sqrt(pow(deltaX,2.0)+ pow(deltaY,2.0) + pow(deltaZ,2.0) )) / deltaTime;
                updateSpeedFilter(raw_speed);
                pose_msg.pose.orientation.x = filtered_speed;
            }
            pose_pub.publish(pose_msg);
            prevPose = pose;
            prevAngle = angle_;
            prevTime = tImLeft;
        }
    }
    catch(const std::exception& e)
    {
        std::cerr << "Standard exception caught: " << e.what() << std::endl;
        exit(1);
    }

}


