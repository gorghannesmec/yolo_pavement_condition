import yaml

def load_db():
    with open("config/db_config.yaml", "r") as file:
         return yaml.safe_load(file)
    
def load_exports():
    with open("config/exports.yaml", "r") as file:
         return yaml.safe_load(file)

def load_gps():
    with open("config/gps.yaml", "r") as file:
         return yaml.safe_load(file)

def load_project_dir():
    with open("config/project_dir.yaml", "r") as file:
         return yaml.safe_load(file)
    
def load_yolo():
    with open("config/yolo.yaml", "r") as file:
         return yaml.safe_load(file)

def load_class_filters():
    with open("config/class_filters.yaml", "r") as file:
        return yaml.safe_load(file)

def load_vikor():
    with open("config/vikor_weights.yaml", "r") as file:
        return yaml.safe_load(file)

def load_arcgis_credentials():
    with open("config/db_config.yaml", "r") as file:
        return yaml.safe_load(file)
