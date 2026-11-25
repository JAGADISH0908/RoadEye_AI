Road Eye – AI-Based Pothole Detection and Road Complaint Management System

 Project Overview :

Road Eye is an AI-based web application developed to detect potholes on roads and manage road-related complaints. The system uses the YOLO object detection model to identify potholes from uploaded road images.
Along with pothole detection, the application allows users to report road problems, submit complaints with location details, and track their complaints using a unique complaint ID. An admin dashboard helps administrators view complaints and update their status.
The main aim of Road Eye is to make pothole detection and road complaint reporting easier, faster, and more organized.

 Objectives :

- Detect potholes in road images using Artificial Intelligence.
- Allow users to report potholes and other road-related problems.
- Collect road location details from users.
- Generate a unique ID for every complaint.
- Allow users to track their complaint status.
- Help administrators manage and update complaints.
- Support better road maintenance and safer roads.

Features :

1. AI-Based Pothole Detection

- Uses the YOLO object detection model.
- Allows users to upload road images.
- Detects potholes in uploaded images.
- Displays detection results with bounding boxes and confidence scores.

2. Road Complaint Reporting

- Allows users to submit road-related complaints.
- Users can enter the road location manually.
- Supports an optional Google Maps location link.
- Generates a unique complaint ID after submission.

3. Complaint Tracking

- Users can track complaints using their unique complaint ID.
- Displays the current status of the complaint.
- Complaint statuses include Pending, In Progress, and Resolved.

4. Admin Dashboard

- Secure admin login.
- View all submitted complaints.
- View complaint details and uploaded images.
- Check reported road locations.
- Update complaint status.
- Manage reported road issues.

5. User-Friendly Interface

- Simple and easy-to-use interface.
- Mobile-friendly design.
- Easy navigation for users and administrators.

 Technologies Used


Python - Backend programming
Flask - Web application framework
YOLO (Ultralytics) - Pothole detection
OpenCV - Image processing
SQLite - Database management
HTML - Web page structure
CSS - Web page styling

Project Structure :

RoadEye_AI/
│
├── app.py
├── index.html
├── admin.html
├── requirements.txt
├── Procfile
├── .python-version
│
├── weights/
│   └── best.pt
│
├── uploads/
│
└── roadeye.db

Installation and Setup :

Follow these steps to run the project locally.
Step 1: Clone the Repository

git clone https://github.com/JAGADISH0908/RoadEye_AI.git

Step 2: Open the Project Folder

cd RoadEye_AI

Step 3: Install Required Packages

pip install -r requirements.txt

Step 4: Run the Application

python app.py

Step 5: Open in Browser

Visit the following address in your browser:

http://127.0.0.1:5000

Future Enhancements :

- Improve pothole detection accuracy.
- Expand the pothole image dataset.
- Enhance complaint management features.
- Add more options for monitoring reported road issues.
- Improve overall system performance and user experience.

Project Information :

Project Name: Road Eye
Project Title: AI-Based Pothole Detection and Road Complaint Management System
Project Type: College Mini Project
Project Domain: Artificial Intelligence and Web Development

 Conclusion

Road Eye combines AI-based pothole detection with a road complaint reporting and management system. It helps users identify potholes, report road-related problems, and track their complaints. The system also helps administrators manage reported issues efficiently, contributing towards better road maintenance and safer roads.
