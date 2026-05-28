import urllib.request
import re

try:
    print("Fetching http://localhost:3000/")
    with urllib.request.urlopen("http://localhost:3000/") as response:
        html = response.read().decode('utf-8')
    print("HTML fetched successfully. Length:", len(html))
    
    # Find all stylesheet links
    css_links = re.findall(r'<link[^>]+rel=["\']stylesheet["\'][^>]*>', html)
    print("Found CSS links:")
    for link in css_links:
        print("  ", link)
        href = re.search(r'href=["\']([^"\']+)["\']', link)
        if href:
            href_url = href.group(1)
            if href_url.startswith('/'):
                href_url = "http://localhost:3000" + href_url
            print("  Fetching CSS content from:", href_url)
            try:
                with urllib.request.urlopen(href_url) as css_response:
                    css_content = css_response.read().decode('utf-8')
                print(f"    CSS loaded successfully. Length: {len(css_content)} bytes")
                # Print first 200 chars and last 200 chars
                print("    Start:", css_content[:200].replace('\n', ' '))
                print("    End:", css_content[-200:].replace('\n', ' '))
            except Exception as e:
                print("    Failed to fetch CSS:", e)
except Exception as e:
    print("Error fetching home page:", e)
