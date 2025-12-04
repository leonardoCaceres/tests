import os

# TRITON
TRITON_SERVER_URL = os.environ.get('TRITON_SERVER_URL', 'localhost:8001')
MODELS_INFO = {
    'facedetect': {
        'input_name': ['prep_input'],
        'output_name': ['_det_bboxes', '_batch_indices'],
        'input_shape': (240, 320),
    },
    'facenet': {
        'input_name': ['input_5'],
        'output_name': ['Bottleneck_BatchNorm'],
        'input_shape': (160,160),
    },
    'facenet_onnx': {
        'input_name': ['inputs'],
        'output_name': ['output_0'],
        'input_shape': (160,160),
    },
    'mobilefacenet': {
        'input_name': ['prep_input'],
        'output_name': ['output'],
        'input_shape': (112,112),
    },
    'facenet_int8': {
        'input_name': ['image_input'],
        'output_name': ['Bottleneck_BatchNorm'],
        'input_shape': (160,160)
    },
}
FACEDETECTION_MODEL = os.environ.get('FACE_DETECTION_MODEL', 'facedetect')
FACE_RECOGNITION_MODEL = os.environ.get('FACE_RECOGNITION_MODEL', 'facenet_onnx')


#QDRANT
QDRANT_URL = os.environ.get('QDRANT_URL', 'http://10.7.129.102:6333')
COLLECTION_NAME = os.environ.get('COLLECTION_NAME', 'person_embeddings')
DISTANCE = os.environ.get('DISTANCE', 'EUCLIDEAN')  # Ex.: "COSINE" or "EUCLIDEAN"
VECTOR_SIZE = int(os.environ.get('VECTOR_SIZE', 128))  # Default vector size for embeddings
BATCH_SIZE_DATABASE = int(os.environ.get('BATCH_SIZE_DATABASE', 2))  # Default batch size for database creation
FACES_DATABASE = os.environ.get('FACES_DATABASE', 'faces_database')  # Directory where face images are stored
