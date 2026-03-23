import paramiko
import os
from paramiko.sftp_client import SFTPClient
from kernel_mas_langgraph.src.utils import get_logger
import time

logger = get_logger(__name__, enable_console=True)


def sftp_file_transfer(sftp: SFTPClient, local_dir: str,
                       remote_dir: str = '.'):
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


def transfer_to_remote(output_dir: str, experiment: str, ssh_hostip: str,
                       ssh_username: str, ssh_password: str):
    logger.info("Connecting to the Davinci board...")
    ssh = paramiko.SSHClient()
    ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    ssh.connect(ssh_hostip, username=ssh_username,
                password=ssh_password)
    logger.info("Connecting to the Davinci board successfully completed.")

    # Set up sftp client for transfering files to Davinci board
    logger.info(f"Transfering files at {output_dir} to the Davinci board...")
    # Now enter experiment folder.
    for _ in range(3):
        try:
            command = f'ls Kernel_MAS/{experiment}'
            stdin, stdout, stderr = ssh.exec_command(command, timeout=60)
            exit_status = stdout.channel.recv_exit_status()
            logger.info("Folder check response...\n")
            if exit_status == 0:
                rmdir_command = f'rm -rf Kernel_MAS/{experiment}'
                logger.info(f'Deleting directory Kernel_MAS/{experiment}')
                stdin, stdout, stderr = ssh.exec_command(
                    rmdir_command, timeout=60)
            mkdir_command = f'mkdir -p Kernel_MAS/{experiment}'
            logger.info(f'Creating directory Kernel_MAS/{experiment}')
            stdin, stdout, stderr = ssh.exec_command(mkdir_command, timeout=60)
        except TimeoutError:
            logger.error(
                'Command execution took longer than 60s! Trying again...')
            time.sleep(1)  # 1 second delay
        sftp = ssh.open_sftp()
        try:
            epath = f'Kernel_MAS/{experiment}'
            logger.info(f'Entering folder {epath}')
            sftp.chdir(os.path.join(f'Kernel_MAS/{experiment}'))
            sftp_file_transfer(sftp, output_dir)
            break
        except IOError:
            logger.error('Experiment directory did not exist! Trying again...')
            time.sleep(1)  # 1 second delay
        finally:
            sftp.close()
    else:
        ssh.close()
        raise Exception('Could not transfer files to the remote machine!')

    ssh.close()
