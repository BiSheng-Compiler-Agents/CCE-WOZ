import os

def find_host_code(local_dir: str) -> str:
    # look for the host code
    for item in os.listdir(local_dir):
        item_path = os.path.join(local_dir, item)
        if os.path.isfile(item_path):
            if 'host' in item:
                return item
            
    raise Exception(f'Could not find host code in the provided directory: {local_dir}')
        