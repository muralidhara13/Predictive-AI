import json

with open(r"C:\Users\DELL\.gemini\antigravity\brain\1eb23621-7f11-4b4f-b63d-355a397d26d8\.system_generated\logs\transcript_full.jsonl", "r", encoding="utf-8") as f:
    for i, l in enumerate(f):
        if "23,84,,,," in l:
            obj = json.loads(l)
            print("Found line:", i, "source:", obj.get("source"), "type:", obj.get("type"), "size:", len(l))
