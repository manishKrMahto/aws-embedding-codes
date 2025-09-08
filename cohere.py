# reference link : https://docs.aws.amazon.com/bedrock/latest/userguide/model-parameters-embed.html

import json
import logging
import boto3
from botocore.exceptions import ClientError

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

def generate_text_embeddings_cohere(model_id, texts, input_type="search_document", embedding_types=None, region="us-east-1"):
    body = json.dumps({
        "texts": texts,
        "input_type": input_type,
        **({"embedding_types": embedding_types} if embedding_types else {})
    })
    
    client = boto3.client('bedrock-runtime', region_name=region)
    
    try:
        resp = client.invoke_model(body=body, modelId=model_id, accept='*/*', contentType='application/json')
        data = json.loads(resp['body'].read())
        return data
    except ClientError as e:
        logging.error("Error: %s", e.response['Error']['Message'])
        raise

# Example usage:
if __name__ == "__main__":
    resp = generate_text_embeddings_cohere(
        model_id="cohere.embed-english-v3",
        texts=["Hello world", "This is a test"],
        input_type="search_document",
        embedding_types=["float", "int8"]
    )
    
    print(json.dumps(resp, indent=2))