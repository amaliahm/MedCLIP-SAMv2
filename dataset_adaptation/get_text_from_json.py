import json

# Load the original JSON file
with open('/mnt/d/dataset/BTReportBraTS23/btreport_brats23.json', 'r') as f:
    data = json.load(f)

# Transform: each key gets the value of its first subkey
transformed = {}
for key, value in data.items():
    first_subkey = next(iter(value))  # gets the first subkey
    transformed[key] = value[first_subkey]

# Save the result
with open('/mnt/d/dataset/BTReportBraTS23/text.json', 'w') as f:
    json.dump(transformed, f, indent=2)