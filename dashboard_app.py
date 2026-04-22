from flask import Flask, render_template, jsonify, request
import gspread
from oauth2client.service_account import ServiceAccountCredentials
from datetime import datetime, timedelta
import pandas as pd
from collections import Counter
import os

app = Flask(__name__)

# Google Sheets connection
def get_sheet():
    scope = [
        'https://spreadsheets.google.com/feeds',
        'https://www.googleapis.com/auth/drive'
    ]
    creds = ServiceAccountCredentials.from_json_keyfile_name('credentials.json', scope)
    client = gspread.authorize(creds)
    return client.open('Student Attendance').sheet1

@app.route('/')
def index():
    """Main dashboard"""
    return render_template('dashboard.html')

@app.route('/api/stats')
def get_stats():
    """Get today's statistics"""
    try:
        sheet = get_sheet()
        records = sheet.get_all_records()
        
        today = datetime.now().strftime("%Y-%m-%d")
        
        # Filter today's records
        today_records = [r for r in records if r.get('Date') == today]
        
        total_students = 50  # Update with your actual total
        present = len(set([r['Name'] for r in today_records]))
        absent = total_students - present
        late = len([r for r in today_records if r.get('Status') == 'Late'])
        
        return jsonify({
            'total': total_students,
            'present': present,
            'absent': absent,
            'late': late,
            'percentage': round((present / total_students) * 100, 1) if total_students > 0 else 0
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/recent')
def get_recent():
    """Get recent attendance entries"""
    try:
        sheet = get_sheet()
        records = sheet.get_all_records()
        
        # Get last 10 records
        recent = records[-10:][::-1]  # Reverse to show newest first
        
        return jsonify(recent)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/weekly')
def get_weekly():
    """Get weekly attendance chart data"""
    try:
        sheet = get_sheet()
        records = sheet.get_all_records()
        
        # Last 7 days
        dates = [(datetime.now() - timedelta(days=i)).strftime("%Y-%m-%d") 
                 for i in range(6, -1, -1)]
        
        daily_counts = {}
        for date in dates:
            daily_counts[date] = len(set([r['Name'] for r in records if r.get('Date') == date]))
        
        return jsonify({
            'labels': [datetime.strptime(d, "%Y-%m-%d").strftime("%d %b") for d in dates],
            'data': [daily_counts[d] for d in dates]
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/students')
def get_students():
    """Get all students with attendance percentage"""
    try:
        sheet = get_sheet()
        records = sheet.get_all_records()
        
        # Count attendance per student
        student_counts = Counter([r['Name'] for r in records])
        
        # Get unique dates
        total_days = len(set([r['Date'] for r in records]))
        
        students = []
        for name, count in student_counts.items():
            percentage = round((count / total_days) * 100, 1) if total_days > 0 else 0
            students.append({
                'name': name,
                'present': count,
                'total': total_days,
                'percentage': percentage
            })
        
        # Sort by percentage
        students.sort(key=lambda x: x['percentage'], reverse=True)
        
        return jsonify(students)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False, use_reloader=False)
