from flwr.client import ClientApp
from flwr.common import Context
from client.federated_client import FederatedClient
from client.trainer import TinyTextTrainer

def client_fn(context: Context):
    # Instantiate the appropriate trainer and inject into client
    if context.node_id % 2 == 0:
        dataset = [("hello", "hi"), ("good", "morning")]
    else:
        dataset = [("bye", "goodbye"), ("see", "you")]
        
    trainer = TinyTextTrainer(dataset=dataset)
    return FederatedClient(trainer=trainer).to_client()

app = ClientApp(client_fn=client_fn)
