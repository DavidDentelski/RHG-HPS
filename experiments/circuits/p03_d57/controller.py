from pathlib import Path
import json,os,time

def store(file, obj):
    temp = file.with_suffix(".part")
    temp.write_text(json.dumps(obj, sort_keys=True, indent=1) + "\n")
    # A Windows sync client may briefly hold the previous file open.
    for attempt in range(15):
        try:
            temp.replace(file)
            return
        except PermissionError:
            if os.name != "nt" or attempt == 14:
                raise
            time.sleep(0.2)
