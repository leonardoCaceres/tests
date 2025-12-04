import os
from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct, UpdateStatus
from qdrant_client.models import Distance, VectorParams
from typing import List
import numpy as np
import time
import tqdm
from parallel.ultra_lite_face_detection.triton_inference import TritonInference
from parallel.ultra_lite_face_detection.variables import QDRANT_URL, COLLECTION_NAME, DISTANCE, VECTOR_SIZE, BATCH_SIZE_DATABASE, FACES_DATABASE

inference = TritonInference()

class QdrantRecognition():
    """
    QdrantRecognition class for recognizing persons based on embeddings
    using a Qdrant server.
    This class assumes that the Qdrant server is already running and
    the collection is already created with embeddings and person names.
    """
    def __init__(self, qdrant_url=QDRANT_URL, collection_name=COLLECTION_NAME,
                 distance=DISTANCE, vector_size=VECTOR_SIZE,
                 batch_size=BATCH_SIZE_DATABASE, database_path=FACES_DATABASE):
        self.client = QdrantClient(url=qdrant_url)
        self.collection_name = collection_name
        self.distance = Distance.COSINE if distance == 'COSINE' else Distance.EUCLID
        self.vector_size = vector_size
        self.batch_size = batch_size
        self.database_path = database_path
    
    def create_collection(self):
        """
        Create a collection in Qdrant if it does not exist
        """
        # try:
        #     collection_exists = self.client.collection_exists(self.collection_name)
        # except Exception as e:
        #     raise RuntimeError(f"Error checking collection existence: {e}")
        
        # if not collection_exists:
            # Create collection with specified parameters
        try:
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(
                    size=self.vector_size,
                    distance=self.distance
                )
            )
        except Exception as e:
            print(f"Trying again. Error creating collection: {e}")
            time.sleep(20)  # Wait for a while before retrying
            try:
                self.client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config=VectorParams(
                        size=self.vector_size,
                        distance=self.distance
                    )
                )
            except Exception as e:
                print(f"Error creating collection after retry: {e}")

        # else:
        #     print(f"Collection '{self.collection_name}' already exists.")

    
    def create_points(self):
        """
        Create points in the Qdrant collection from images in the database path.
        This method processes images in batches, extracts embeddings using Triton Inference,
        and adds them to the Qdrant collection.
        """

        person_images = {}
        embeddings_dict = {}
        file_list = os.listdir(self.database_path)
        n_files = len(file_list)
        
        # Use tqdm for the first loop to show progress when processing images
        for i, filename in enumerate(tqdm.tqdm(file_list, desc="Processing images")):
            person_name = filename.split('.')[0]
            person_path = os.path.join(self.database_path, filename)
            person_images[person_name] = person_path

            if (i+1) % self.batch_size == 0 or ((i+1)==n_files):
                embeddings_dict.update(inference.database_inference(person_images))
                person_images = {} 
        
        points = []
        for i, (person_name, embedding) in enumerate(tqdm.tqdm(embeddings_dict.items(), desc="Creating database points")):
            points.append(PointStruct(
                id=i,
                vector=embedding,
                payload={"person_name": person_name} 
            ))
        
        try:
            operation_info = self._add_points(points)
            print(f"Successfully added {len(points)} points to the collection")
            return operation_info
        except Exception as e:
            raise RuntimeError(f"Error adding points to collection: {e}")

    def _add_points(self, points: List[PointStruct]) -> UpdateStatus:
        operation_info = self.client.upsert(
            collection_name=self.collection_name,
            wait=True,
            points=points,
        )
        return operation_info
    
    def recognition(self, embeddings: List[np.ndarray]) -> List[str]:
        """
        Perform recognition on a list of embeddings
        Args:
            embeddings: List of embeddings to recognize
        Returns:
            List of person names
            List of distances
        """
        person_names = []
        distances = []
        for embedding in embeddings:
            search_result = self.client.query_points(
                collection_name=self.collection_name,
                query=embedding,
                with_payload=True,
                limit=1
            ).points
            person_name = search_result[0].payload['person_name']   # person_name is stored in payload
            distance = search_result[0].score   # distance is stored in score
            person_names.append(str(person_name))
            distances.append(float(distance))
        return person_names, distances
    
if __name__ == "__main__":
    # Create Collection in Qdrant
    qdrant_recognition = QdrantRecognition()
    qdrant_recognition.create_collection()
    print(f"Collection '{COLLECTION_NAME}' is on.")
    qdrant_recognition.create_points()


# docker run -p 6333:6333 -p 6334:6334 -v "$(pwd)/qdrant_storage:/qdrant/storage:z" qdrant/qdrant
# docker run --rm -p8000:8000 -p8001:8001 -p8002:8002 -v ~/Downloads/model_repository:/models nvcr.io/nvidia/tritonserver:24.01-py3 tritonserver --model-repository=/models
