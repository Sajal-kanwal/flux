import re

# Read template CSS
with open("d:/ML/ML Project/Template/kyoto-transformer-blend.html", "r", encoding="utf-8") as f:
    html_content = f.read()

style_match = re.search(r'<style>(.*?)</style>', html_content, re.DOTALL)
if not style_match:
    print("No style tag in template!")
    exit(1)

template_css = style_match.group(1)

# Read globals.css
with open("d:/ML/ML Project/frontend/app/globals.css", "r", encoding="utf-8") as f:
    globals_css = f.read()

# Parse rules in template
template_rules = re.findall(r'(\.[a-zA-Z0-9\-_:,]+|\bbody\b|\bhtml\b)\s*\{([^}]+)\}', template_css)
globals_rules = re.findall(r'(\.[a-zA-Z0-9\-_:,]+|\bbody\b|\bhtml\b)\s*\{([^}]+)\}', globals_css)

template_dict = {selector.strip(): content.strip() for selector, content in template_rules}
globals_dict = {selector.strip(): content.strip() for selector, content in globals_rules}

print(f"Template selectors: {len(template_dict)}")
print(f"Globals selectors: {len(globals_dict)}")

missing = []
for selector in template_dict:
    if selector not in globals_dict:
        missing.append(selector)

if missing:
    print("Selectors in Template but MISSING from globals.css:")
    for m in missing:
        print("  ", m)
else:
    print("All template selectors are present in globals.css!")
    
# Let's also check if globals.css has any additional selectors
extra = []
for selector in globals_dict:
    if selector not in template_dict:
        extra.append(selector)
if extra:
    print("Extra selectors in globals.css:")
    for e in extra[:10]:
        print("  ", e)
