import tomllib


with open("configs/config.toml", "rb") as f:
    config = tomllib.load(f)


def get(path):
    keys = path.split(".")
    
    current = config
    for key in keys:
        if key not in current:
            raise KeyError(f"Could not find config path: {path}. Config key {key} does not exist.")
        
        current = current[key]
    
    return current
