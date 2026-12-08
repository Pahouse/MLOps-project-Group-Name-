package main

import (
	"context"
	"fmt"
	"strings"
	"time"

	"dagger/pipeline/internal/dagger"
	//"dagger.io/dagger/dag"
)

type Pipeline struct{}

// Env builds the Python environment with the project's dependencies installed
func (m *Pipeline) Env(
	// +defaultPath="/"
	// +ignore=[".git", ".venv", "**/__pycache__", "dagger"]
	source *dagger.Directory,
) *dagger.Container {
	return dag.Container().
		From("python:3.12-slim").
		WithMountedCache("/root/.cache/pip", dag.CacheVolume("pip-cache")). // reuse downloaded wheels
		// CPU-only torch wheels: much smaller than the default CUDA build
		WithEnvVariable("PIP_EXTRA_INDEX_URL", "https://download.pytorch.org/whl/cpu").
		WithWorkdir("/app").
		// Copy ONLY requirements.txt first, so this install step stays cached
		// until requirements.txt itself changes (code edits won't trigger a reinstall).
		WithFile("/app/requirements.txt", source.File("requirements.txt")).
		WithExec([]string{"pip", "install", "-r", "requirements.txt"}).
		// Now bring in the rest of the code; only this cheap step reruns on code changes
		WithDirectory("/app", source)
}

// Train runs the training script and returns the artifacts directory
// (vial_cnn_model.pth, model_results.json, drift/class/image stats JSONs)
func (m *Pipeline) Train(
	// +defaultPath="/"
	// +ignore=[".git", ".venv", "**/__pycache__", "dagger", "artifacts", "mlflow-state", "models"]
	source *dagger.Directory,
) *dagger.Directory {
	return m.trained(source).Directory("/app/artifacts")
}

// Deploy trains the model, then runs deployment.py: picks the best MLflow run,
// promotes it to Production, exports it, serves it locally and smoke-tests
// the endpoint + drift check. Returns the exported servable model (models/model).
func (m *Pipeline) Deploy(
	// +defaultPath="/"
	// +ignore=[".git", ".venv", "**/__pycache__", "dagger", "artifacts", "mlflow-state", "models"]
	source *dagger.Directory,
) *dagger.Directory {
	return m.trained(source).
		WithExec([]string{"python", "./source/deployment.py"}).
		Directory("/app/models/model")
}

// trained is the environment after training.py has run, so artifacts/,
// mlflow-state/ and data/ exist for later steps. Not exposed to the CLI.
// Train and Deploy share this step, so with the same source the training
// run is cached and not repeated.
func (m *Pipeline) trained(source *dagger.Directory) *dagger.Container {
	return m.Env(source).
		// Fetch the DVC-tracked data (data/*/metadata.csv) that is git-ignored.
		// .git is excluded from the source, so tell DVC to run without git.
		WithExec([]string{"sh", "-c",
			"printf '[core]\\n    no_scm = true\\n' > .dvc/config.local && dvc pull"}).
		WithExec([]string{"python", "./source/training.py"})
}

// ServeImage builds the slim serving image: a fresh python:3.12-slim with
// ONLY what is needed to answer prediction requests. It does not build on
// Env, which has the whole dev requirements.txt (jupyter, ruff, ...) and the
// whole repo.
//
// Contents of the image (workdir /app):
//
//	models/model/                         exported model (output of Deploy)
//	artifacts/drift_baseline_stats.json   drift baseline (output of training)
//	source/serve.py, source/deployment.py the web server + drift functions
//
// Try it locally:
//
//	dagger call serve-image as-service --args=uvicorn,source.serve:app,--host,0.0.0.0,--port,5001 up --ports 5001:5001
func (m *Pipeline) ServeImage(
	// +defaultPath="/"
	// +ignore=[".git", ".venv", "**/__pycache__", "dagger", "artifacts", "mlflow-state", "models"]
	source *dagger.Directory,
) *dagger.Container {
	model := m.Deploy(source)
	baseline := m.trained(source).File("/app/artifacts/drift_baseline_stats.json")

	return dag.Container().
		From("python:3.12-slim"). // must match the model's python_env.yaml (3.12)
		WithMountedCache("/root/.cache/pip", dag.CacheVolume("pip-cache")).
		// CPU-only torch: the CUDA build is several GB and the server has no GPU
		WithEnvVariable("PIP_EXTRA_INDEX_URL", "https://download.pytorch.org/whl/cpu").
		WithWorkdir("/app").
		// 1) Install dependencies first, so this big layer is reused as long
		//    as requirements-serve.txt doesn't change. It is the complete,
		//    pinned list for serving (model loading + web server); it does not
		//    depend on the trained model, so it needn't wait for training.
		WithFile("/app/requirements-serve.txt", source.File("requirements-serve.txt")).
		WithExec([]string{"pip", "install", "-r", "requirements-serve.txt"}).
		WithoutEnvVariable("PIP_EXTRA_INDEX_URL").
		// 2) Then the small, frequently changing parts: model + code.
		WithDirectory("/app/models/model", model).
		WithFile("/app/artifacts/drift_baseline_stats.json", baseline).
		WithFile("/app/source/serve.py", source.File("source/serve.py")).
		WithFile("/app/source/deployment.py", source.File("source/deployment.py")).
		// 3) How the container starts. Port must match http_port in app.yaml.
		WithExposedPort(5001).
		WithEntrypoint([]string{"uvicorn", "source.serve:app", "--host", "0.0.0.0", "--port", "5001"})
}

// Publish builds the serving image (ServeImage) and pushes it to
// ghcr.io/<owner>/model-serve:<tag>. Returns the image ref.
func (m *Pipeline) Publish(
	ctx context.Context,
	// +defaultPath="/"
	// +ignore=[".git", ".venv", "**/__pycache__", "dagger", "artifacts", "mlflow-state", "models"]
	source *dagger.Directory,
	owner string,
	tag string,
	ghUser string,
	ghToken *dagger.Secret,
) (string, error) {
	ref := fmt.Sprintf("ghcr.io/%s/model-serve:%s", strings.ToLower(owner), tag)
	return m.ServeImage(source).
		WithRegistryAuth("ghcr.io", ghUser, ghToken).
		Publish(ctx, ref)
}

// Test runs the linter and the unit tests inside the project environment.
// Used by the CI workflow on every push and pull request.
func (m *Pipeline) Test(
	ctx context.Context,
	// +defaultPath="/"
	// +ignore=[".git", ".venv", "**/__pycache__", "dagger", "artifacts", "mlflow-state", "models"]
	source *dagger.Directory,
) (string, error) {
	return m.Env(source).
		// Test-only tools, kept out of the pinned requirements.txt
		WithExec([]string{"pip", "install", "ruff", "pytest"}).
		WithExec([]string{"ruff", "check", "."}).
		WithExec([]string{"pytest", "-q"}).
		Stdout(ctx)
}

// DeployAzure points the existing Azure Container App at a new image
// (ghcr.io/<owner>/model-serve:<tag>) and returns the app's hostname.
// Use the same owner and tag as Publish. Logs in with a service principal.
func (m *Pipeline) DeployAzure(
	ctx context.Context,
	owner string,
	tag string,
	clientId string,
	clientSecret *dagger.Secret,
	tenantId string,
	// +default="mlops-itu-rg"
	resourceGroup string,
	// +default="mlops-itu-jtk"
	appName string,
) (string, error) {
	image := fmt.Sprintf("ghcr.io/%s/model-serve:%s", strings.ToLower(owner), tag)

	script := `set -e
az login --service-principal -u "$AZ_CLIENT_ID" -p "$AZ_CLIENT_SECRET" --tenant "$AZ_TENANT_ID" --output none
az extension add --name containerapp --upgrade --only-show-errors
az containerapp update --name "$APP" --resource-group "$RG" --image "$IMAGE" \
  --query properties.configuration.ingress.fqdn -o tsv`

	return dag.Container().
		From("mcr.microsoft.com/azure-cli:latest").
		WithEnvVariable("AZ_CLIENT_ID", clientId).
		WithSecretVariable("AZ_CLIENT_SECRET", clientSecret).
		WithEnvVariable("AZ_TENANT_ID", tenantId).
		WithEnvVariable("RG", resourceGroup).
		WithEnvVariable("APP", appName).
		WithEnvVariable("IMAGE", image).
		// Dagger caches results; this forces the deploy to run every time
		WithEnvVariable("CACHE_BUSTER", time.Now().String()).
		WithExec([]string{"bash", "-c", script}).
		Stdout(ctx)
}
