from segment_anything import sam_model_registry, SamPredictor
import cv2
import numpy as np

checkpoint = "../../../sam_vit_h_4b8939.pth"
model_type = "vit_h"
image_path = "../../../data/nuscenes/v1.0-trainval/samples/CAM_BACK/n008-2018-05-21-11-06-59-0400__CAM_BACK__1526915243037570.jpg"
sam = sam_model_registry[model_type](checkpoint=checkpoint)
sam.to(device='cuda')
predictor = SamPredictor(sam)

image = cv2.imread('image_path')
predictor.set_image(image)
image_embedding = predictor.get_image_embedding().cpu().numpy()
np.save("dogs_embedding.npy", image_embedding)