import urllib.request
import re

try:
    print("Fetching http://localhost:3000/terminal")
    with urllib.request.urlopen("http://localhost:3000/terminal") as response:
        html = response.read().decode('utf-8')
    print("HTML fetched successfully. Length:", len(html))
    
    # Find all stylesheet links
    css_links = re.findall(r'<link[^>]+rel=["\']stylesheet["\'][^>]*>', html)
    print("Found CSS links:")
    for link in css_links:
        print("  ", link)
except Exception as e:
    print("Error fetching terminal page:", e)
