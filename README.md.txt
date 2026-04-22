# Face Recognition Attendance System

##  Overview
A real-time attendance system that uses face recognition to automatically detect and mark attendance of students using a webcam.

##  Features
- Real-time face detection and recognition
- Automated attendance marking
- Flask-based dashboard for viewing records
- Dataset training and image processing

##  Tech Stack
- Python
- OpenCV
- face_recognition
- Flask

##  Project Structure
- attendance_fast.py → Main attendance system
- dashboard_app.py → Flask dashboard
- dataset/ → Training images

##  How to Run
1. Install dependencies:
   pip install -r requirements.txt

2. Run attendance system:
   python attendance_fast.py

3. Run dashboard:
   python dashboard_app.py

##  Future Improvements
- Improve recognition accuracy
- Add database integration
- Deploy dashboard online