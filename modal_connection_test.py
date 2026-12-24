import modal

app = modal.App("gdn-connection-test")

@app.function()
def hello():
    return "Modal connection successful!"

@app.local_entrypoint()
def main():
    print(hello.remote())