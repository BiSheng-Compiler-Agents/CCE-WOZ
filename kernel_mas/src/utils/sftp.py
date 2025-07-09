import paramiko
import os
from paramiko.sftp_client import SFTPClient

def sftp_file_transfer(sftp: SFTPClient, local_dir: str, remote_dir: str = '.'):
    for item in os.listdir(local_dir):
        local_path = os.path.join(local_dir, item)
        remote_path = os.path.join(remote_dir, item)
        if os.path.isdir(local_path):
            try:
                sftp.mkdir(remote_path)
            except OSError:
                pass
            sftp_file_transfer(sftp, local_path, remote_path)
        else:
            sftp.put(local_path, remote_path)
