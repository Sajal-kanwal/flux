import urllib.request
import re

try:
    with urllib.request.urlopen("http://localhost:3000/") as response:
        html = response.read().decode('utf-8')
    css_links = re.findall(r'<link[^>]+rel=["\']stylesheet["\'][^>]*>', html)
    for link in css_links:
        href = re.search(r'href=["\']([^"\']+)["\']', link)
        if href:
            href_url = href.group(1)
            if href_url.startswith('/'):
                href_url = "http://localhost:3000" + href_url
            with urllib.request.urlopen(href_url) as css_response:
                css_content = css_response.read().decode('utf-8')
            
            print(f"Checking {href_url}...")
            for cls in ['.shell', '.sidebar', '.brand', '.brand-seal', '.nav', '.nav-btn', '.status-card']:
                if cls in css_content:
                    print(f"  Class {cls} is FOUND in CSS!")
                else:
                    print(f"  Class {cls} is MISSING from CSS!")
except Exception as e:
    print("Error:", e)
