import urllib.request
import re

try:
    print("Fetching /terminal HTML...")
    with urllib.request.urlopen("http://localhost:3000/terminal") as response:
        html = response.read().decode('utf-8')
    
    # Save the html to a file to inspect
    with open("d:/ML/ML Project/scratch/terminal.html", "w", encoding="utf-8") as f:
        f.write(html)
    print("Saved /terminal HTML to scratch/terminal.html")
    
    # Let's inspect the tags around sidebar
    sidebar_match = re.search(r'<aside.*?>.*?</aside>', html, re.DOTALL)
    if sidebar_match:
        print("Sidebar tag found in HTML:")
        print(sidebar_match.group(0)[:300])
    else:
        print("Sidebar tag NOT found in HTML!")
        
except Exception as e:
    print("Error:", e)
