# reference link : https://aws.amazon.com/blogs/machine-learning/get-started-with-amazon-titan-text-embeddings-v2-a-new-state-of-the-art-embeddings-model-on-amazon-bedrock/

import json
import boto3
from botocore.exceptions import ClientError

def embed_titan_g1_text(model_id, input_text, dimensions=1024, normalize=True, embedding_types=None, region="us-east-1"):
    payload = {
        "inputText": input_text,
        "dimensions": dimensions,
        "normalize": normalize,
        **({"embeddingTypes": embedding_types} if embedding_types else {})
    }
    
    body = json.dumps(payload)
    client = boto3.client('bedrock-runtime', region_name=region)
    
    try:
        resp = client.invoke_model(body=body, modelId=model_id, accept='application/json', contentType='application/json')
        return json.loads(resp['body'].read())
    except ClientError as e:
        print("Error:", e.response["Error"]["Message"])
        raise

# Example:
if __name__ == "__main__":
    resp = embed_titan_g1_text(
        model_id="amazon.titan-embed-text-v1",
        input_text="What AWS services do you offer?",
        dimensions=512,
        normalize=True,
        embedding_types=["float"]
    )
    
    print(resp)