from datetime import datetime
import os

def make_directory(directory, default = ""):
    directory = os.path.join(directory, default)
    if not os.path.exists(directory):
        os.makedirs(directory)
    return directory

def get_datefile():
    c = datetime.now()

    current_date = c.strftime('%Y-%m-%d')
    current_time = c.strftime('%H-%M-%S')

    directories = {"date": current_date,
                   "time": current_time}
    return f"{current_date}/{current_time}"

def set_up_directories():
    c = datetime.now()
    current_date = c.strftime('%Y-%m-%d')
    current_time = c.strftime('%H-%M-%S')

    directories = {"default": "export",
                   "date": current_date,
                   "time": current_time}
    directories["default"] = directories["default"] + "/" + directories["date"] + "/" + directories["time"]

    # setting up directories
    if not os.path.isdir(directories["default"]):
        os.makedirs(directories["default"])

    os.startfile(os.path.realpath(directories["default"]))
    os.makedirs(directories["default"]+"/particle_export")

    return directories