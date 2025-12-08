FROM ros:humble

RUN apt-get update && apt-get install -y vim mesa-utils ros-humble-pinocchio python3-pip
RUN pip install scipy numpy pybullet
RUN echo ". /opt/ros/humble/setup.bash" >> /root/.bashrc

