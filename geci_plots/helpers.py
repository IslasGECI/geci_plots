import json

def read_json(path):
    with open(path, "r") as read_file:
        data = json.load(read_file)
    return data


