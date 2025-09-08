# reference link : https://docs.aws.amazon.com/bedrock/latest/userguide/model-parameters-titan-embed-text.html

import json
import boto3
from botocore.exceptions import ClientError

def embed_titan_v2_text(model_id, input_text, dimensions=256, normalize=True, region="us-west-2"):
    payload = {
        "inputText": input_text,
        "dimensions": dimensions,
        "normalize": normalize
    }
    
    body = json.dumps(payload)
    client = boto3.client('bedrock-runtime', region_name=region)
    
    try:
        resp = client.invoke_model(body=body, modelId=model_id, accept='application/json', contentType='application/json')
        data = json.loads(resp['body'].read())
        return data.get("embedding") or data.get("embeddingsByType")
    except ClientError as e:
        print("Error:", e.response["Error"]["Message"])
        raise

if __name__ == "__main__":
    embedding = embed_titan_v2_text(
        model_id="amazon.titan-embed-text-v2:0",
        input_text="Amazon Bedrock provides foundation models through an API without managing infrastructure",
        dimensions=512,
        normalize=True
    )
    
    print("Embedding:", embedding[:5], "... (length:", len(embedding), ")")