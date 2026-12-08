package tests

import (
	"encoding/json"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strings"
	"testing"
)

// This file sits in <repo>/tests, so the repo root is one level up.
const repoRoot = ".."

// The files training.py saves into artifacts/.
var artifactFiles = []string{
	"vial_cnn_model.pth",
	"model_results.json",
	"drift_baseline_stats.json",
	"class_names.json",
	"image_statistics.json",
}

// Runs the real training pipeline through Dagger and checks that the model
// artifact (and the other output files) are produced.
// Slow (several minutes the first time), so `go test -short` skips it.
func TestTrainingProducesModelArtifact(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping slow training test in -short mode")
	}
	if _, err := exec.LookPath("dagger"); err != nil {
		t.Skip("dagger CLI is not installed")
	}

	// Run `dagger call train` and export the artifacts/ folder it returns.
	outDir := t.TempDir()
	cmd := exec.Command("dagger", "call", "train", "export", "--path", outDir)
	cmd.Dir = repoRoot
	if output, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("dagger call train failed: %v\n%s", err, output)
	}

	// Every expected file exists and is not empty.
	for _, name := range artifactFiles {
		info, err := os.Stat(filepath.Join(outDir, name))
		if err != nil {
			t.Errorf("missing artifact %s", name)
		} else if info.Size() == 0 {
			t.Errorf("artifact %s is empty", name)
		}
	}

	// model_results.json is valid JSON and has the metrics we expect.
	data, err := os.ReadFile(filepath.Join(outDir, "model_results.json"))
	if err != nil {
		t.Fatalf("cannot read model_results.json: %v", err)
	}
	var results map[string]any
	if err := json.Unmarshal(data, &results); err != nil {
		t.Fatalf("model_results.json is not valid JSON: %v", err)
	}
	for _, key := range []string{"accuracy", "f1_score", "precision", "recall", "roc_auc"} {
		if _, ok := results[key]; !ok {
			t.Errorf("model_results.json has no %q", key)
		}
	}
}

// The serving image must listen on the port the Azure app forwards traffic to.
func TestServingPortMatchesAzureSpec(t *testing.T) {
	mainGo := readFile(t, "dagger/main.go")
	appYaml := readFile(t, "infra/azure/app.yaml")

	exposed := regexp.MustCompile(`WithExposedPort\((\d+)\)`).FindStringSubmatch(mainGo)
	target := regexp.MustCompile(`targetPort:\s*(\d+)`).FindStringSubmatch(appYaml)
	if exposed == nil || target == nil {
		t.Fatal("could not find the port in dagger/main.go or infra/azure/app.yaml")
	}
	if exposed[1] != target[1] {
		t.Errorf("image exposes port %s but Azure targetPort is %s", exposed[1], target[1])
	}
}

// The README requires /health and /invocations endpoints.
func TestServerHasRequiredEndpoints(t *testing.T) {
	serve := readFile(t, "source/serve.py")
	for _, route := range []string{`"/health"`, `"/invocations"`} {
		if !strings.Contains(serve, route) {
			t.Errorf("source/serve.py does not define %s", route)
		}
	}
}

func readFile(t *testing.T, relPath string) string {
	t.Helper()
	b, err := os.ReadFile(filepath.Join(repoRoot, relPath))
	if err != nil {
		t.Fatalf("cannot read %s: %v", relPath, err)
	}
	return string(b)
}
