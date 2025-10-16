from kernel_mas.src.utils import get_logger
import os
import sys
sys.path.insert(0, '.')

logger = get_logger(__name__, enable_console=True)


def find_host_code(local_dir: str, dsl: str) -> str:
    logger.info(f"Looking for host code at {local_dir}...")
    if dsl == 'triton':
        keyword = 'cuda_host'
    elif dsl == 'cce':
        keyword = 'ascend_host'
    else:
        raise ValueError(f'Unknown dsl: {dsl}!')
    # look for the host code
    for item in os.listdir(local_dir):
        item_path = os.path.join(local_dir, item)
        if os.path.isfile(item_path):
            if keyword in item:
                logger.info(
                    f"Looking for host code at {local_dir} successfully completed.")
                return item

    logger.error(
        f'Could not find host code in the provided directory: {local_dir}')
    raise Exception(
        f'Could not find host code in the provided directory: {local_dir}')
