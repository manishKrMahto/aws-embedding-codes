# reference link : https://docs.aws.amazon.com/bedrock/latest/userguide/titan-multiemb-models.html

import json
import boto3
from botocore.exceptions import ClientError

def embed_multimodal_titan(model_id, input_text=None, input_image_b64=None, output_embedding_length=1024, region="us-east-1"):
    payload = {}
    
    if input_text:
        payload["inputText"] = input_text
    if input_image_b64:
        payload["inputImage"] = input_image_b64
    payload["embeddingConfig"] = {"outputEmbeddingLength": output_embedding_length}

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
    result = embed_multimodal_titan(
        model_id="amazon.titan-embed-image-v1",
        input_text="A cat sitting on a sofa looking out the window",
        output_embedding_length=384
    )
    
    print(result)