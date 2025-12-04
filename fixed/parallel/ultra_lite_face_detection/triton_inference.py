import numpy as np
import grpc
from PIL import Image, ImageOps
import tritongrpcclient
from typing import List, Union
from parallel.ultra_lite_face_detection.variables import TRITON_SERVER_URL, MODELS_INFO, FACEDETECTION_MODEL, FACE_RECOGNITION_MODEL

class TritonInference:
    def __init__(self, server_url=TRITON_SERVER_URL):
        self.triton_client = tritongrpcclient.InferenceServerClient(url=server_url)
        self.detection_shape = MODELS_INFO[FACEDETECTION_MODEL]['input_shape']
        self.detection_input_name = MODELS_INFO[FACEDETECTION_MODEL]['input_name']
        self.detection_output_name = MODELS_INFO[FACEDETECTION_MODEL]['output_name']
        self.recognition_shape = MODELS_INFO[FACE_RECOGNITION_MODEL]['input_shape']
        self.recognition_input_name = MODELS_INFO[FACE_RECOGNITION_MODEL]['input_name']
        self.recognition_output_name = MODELS_INFO[FACE_RECOGNITION_MODEL]['output_name']
    
    def _preprocess_image(self, images: Union[Image.Image, np.ndarray], shape: tuple) -> np.ndarray:
        batch = [
            np.expand_dims(
                np.array(
                    image.resize(shape, Image.Resampling.LANCZOS) if isinstance(image, Image.Image) \
                    else Image.fromarray(image).resize(shape, Image.Resampling.LANCZOS)
                ),
                axis=0,
            )
            for image in images
        ]
        concatenated_batch = np.concatenate(batch, axis=0).astype(np.float32)
        return concatenated_batch

    def detect_faces(self, images: List[Union[Image.Image, np.ndarray]]) -> List[np.ndarray]:

        concatenated_batch = self._preprocess_image(images, self.detection_shape)

        inputs = []
        inputs.append(tritongrpcclient.InferInput(MODELS_INFO[FACEDETECTION_MODEL]['input_name'][0], concatenated_batch.shape, 'FP32'))
        inputs[0].set_data_from_numpy(concatenated_batch)

        outputs = []
        for output_name in MODELS_INFO[FACEDETECTION_MODEL]['output_name']:
            outputs.append(tritongrpcclient.InferRequestedOutput(output_name))

        results = self.triton_client.infer(model_name=FACEDETECTION_MODEL, inputs=inputs, outputs=outputs)
        
        boxes = results.as_numpy('_det_bboxes')
        batch_indices = results.as_numpy('_batch_indices')
        
        return boxes, batch_indices
    
    def recognize_faces(self, faces: List[Union[Image.Image, np.ndarray]]) -> List[np.ndarray]:

        concatenated_batch = self._preprocess_image(faces, self.recognition_shape)
        concatenated_batch = np.transpose(concatenated_batch, (0, 3, 1, 2))  # Convert to [batch, channels, height, width]

        inputs = []
        inputs.append(tritongrpcclient.InferInput(MODELS_INFO[FACE_RECOGNITION_MODEL]['input_name'][0], concatenated_batch.shape, 'FP32'))
        inputs[0].set_data_from_numpy(concatenated_batch)

        outputs = []
        for output_name in MODELS_INFO[FACE_RECOGNITION_MODEL]['output_name']:
            outputs.append(tritongrpcclient.InferRequestedOutput(output_name))
        
        results = self.triton_client.infer(model_name=FACE_RECOGNITION_MODEL, inputs=inputs, outputs=outputs)

        embeddings = results.as_numpy(MODELS_INFO[FACE_RECOGNITION_MODEL]['output_name'][0])
        embeddings = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)
        return embeddings
    
    def database_inference(self, image_dict: dict) -> dict:
        """
        Perform face detection and recognition batch inference
        on a dictionary of images patghs as values and their names as keys.
        Args:
            image_dict: Dictionary with image paths as values and their names as keys.
        Returns:
            Dictionary with names as keys and their corresponding embeddings list as values.
        """
        images = [Image.open(path) for path in image_dict.values()]
        boxes, batch_indices = self.detect_faces(images)

        faces = []
        for i, (box, batch_index) in enumerate(zip(boxes, batch_indices)):
            img = images[batch_index]
            img_width, img_height = img.size
            face = img.crop(
                (
                    int(box[0] * img_width),
                    int(box[1] * img_height),
                    int(box[2] * img_width),
                    int(box[3] * img_height),
                )
            )
            faces.append(ImageOps.exif_transpose(face))

        embeddings = self.recognize_faces(faces)
        
        output = {
            name: embedding.tolist() for name, embedding in zip(image_dict.keys(), embeddings)
            }
        return output

