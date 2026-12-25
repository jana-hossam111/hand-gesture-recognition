import os
import shutil
import kagglehub

path = kagglehub.dataset_download("innominate817/hagrid-sample-30k-384p")
print("Downloaded to:", path)

# ننقل نسخة لفولدر data جوه المشروع
shutil.copytree(path, "data", dirs_exist_ok=True)
print(os.listdir("data"))
print(os.listdir("data/hagrid_30k"))