import gspread
from oauth2client.service_account import ServiceAccountCredentials
from datetime import datetime

print("Testing Google Sheets connection...\n")

# Setup
scope = [
    'https://spreadsheets.google.com/feeds',
    'https://www.googleapis.com/auth/drive'
]

print("1. Loading credentials...")
try:
    creds = ServiceAccountCredentials.from_json_keyfile_name(
        'credentials.json', 
        scope
    )
    print("   ✅ Credentials loaded")
except FileNotFoundError:
    print("   ❌ credentials.json not found!")
    print("   Make sure it's in C:\\AttendanceProject\\")
    exit()

print("\n2. Authorizing...")
client = gspread.authorize(creds)
print("   ✅ Authorized")

print("\n3. Opening sheet...")
try:
    sheet = client.open('Student Attendance').sheet1
    print("   ✅ Sheet opened")
except:
    print("   ❌ Cannot open sheet!")
    print("   Make sure:")
    print("   - Sheet is named exactly 'Student Attendance'")
    print("   - You shared it with service account email")
    exit()

print("\n4. Testing write...")
now = datetime.now()
test_data = [
    "TEST_USER",
    now.strftime("%Y-%m-%d"),
    now.strftime("%H:%M:%S"),
    "Present"
]

sheet.append_row(test_data)
print("   ✅ Write successful")

print("\n5. Testing read...")
all_rows = sheet.get_all_records()
print(f"   ✅ Read {len(all_rows)} rows")

if len(all_rows) > 0:
    print(f"\n   Last entry: {all_rows[-1]}")

print("\n" + "="*50)
print("✅ ALL TESTS PASSED!")
print("Google Sheets integration is working.")
print("="*50)