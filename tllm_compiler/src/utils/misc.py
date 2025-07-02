import subprocess


def kill_processes(process_name):
    try:
        # Execute the pkill -9 command
        subprocess.run(["pkill", "-9", process_name], check=True)
        # print(f"Successfully sent SIGKILL to all processes named '{process_name}'")
    except subprocess.CalledProcessError:
        pass
        # pkill returns non-zero exit status if no processes are found
        # print(f"No processes found with name '{process_name}'")
    except Exception as e:
        pass
        # print(f"Error: {e}")