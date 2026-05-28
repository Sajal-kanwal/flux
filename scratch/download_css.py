import urllib.request
import re

try:
    with urllib.request.urlopen("http://localhost:3000/") as response:
        html = response.read().decode('utf-8')
    css_links = re.findall(r'<link[^>]+rel=["\']stylesheet["\'][^>]*>', html)
    for idx, link in enumerate(css_links):
        href = re.search(r'href=["\']([^"\']+)["\']', link)
        if href:
            href_url = href.group(1)
            if href_url.startswith('/'):
                href_url = "http://localhost:3000" + href_url
            with urllib.request.urlopen(href_url) as css_response:
                css_content = css_response.read().decode('utf-8')
            
            filename = f"d:/ML/ML Project/scratch/loaded_css_{idx}.css"
            with open(filename, "w", encoding="utf-8") as f:
                f.write(css_content)
            print(f"Saved {href_url} to {filename}")
except Exception as e:
    print("Error:", e)
