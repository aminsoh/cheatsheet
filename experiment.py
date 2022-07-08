# ##### Weights & Biases #####

import wandb

wandb.init(project="my-project", config={
    "learning_rate": 1e-3,
    "epochs": 10,
    "batch_size": 32,
})

for epoch in range(10):
    wandb.log({"train_loss": train_loss, "val_loss": val_loss, "epoch": epoch})

artifact = wandb.Artifact('model', type='model')
artifact.add_file('best_model.pt')
wandb.log_artifact(artifact)

sweep_config = {
    'method': 'bayes',
    'metric': {'name': 'val_loss', 'goal': 'minimize'},
    'parameters': {
        'learning_rate': {'min': 1e-5, 'max': 1e-2, 'distribution': 'log_uniform_values'},
        'batch_size': {'values': [16, 32, 64]},
    }
}
sweep_id = wandb.sweep(sweep_config, project="my-project")
wandb.agent(sweep_id, function=train, count=20)
wandb.finish()

# ##### MLflow #####

import mlflow, mlflow.pytorch

mlflow.set_tracking_uri("http://localhost:5000")
mlflow.set_experiment("classification")

with mlflow.start_run():
    mlflow.log_params({"lr": 1e-3, "epochs": 10})
    for epoch in range(10):
        mlflow.log_metrics({"train_loss": train_loss, "val_loss": val_loss}, step=epoch)
    mlflow.pytorch.log_model(model, "model")
    mlflow.log_artifact("cm.png")
