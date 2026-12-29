package main

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"strings"
	"time"

	"github.com/jackc/pgx/v5/pgxpool"
)

type RAGOptions struct {
	Query      string
	Limit      int
	ModelEmbed string
	ModelGen   string
	PyBaseURL  string
	OllamaURL  string
	JSONOutput bool
}

func RunCLIQuery(ctx context.Context, pool *pgxpool.Pool, opts RAGOptions) error {
	question := strings.TrimSpace(opts.Query)
	if question == "" {
		return fmt.Errorf("la consulta no puede estar vacía")
	}

	start := time.Now()
	pyClient := &http.Client{Timeout: 60 * time.Second}

	results, err := SearchVector(ctx, pool, pyClient, opts.PyBaseURL, opts.ModelEmbed, question, opts.Limit)
	if err != nil {
		return fmt.Errorf("error en búsqueda vectorial: %w", err)
	}

	prompt := buildRAGPrompt(question, results)
	answer, err := CallOllama(ctx, opts.OllamaURL, opts.ModelGen, prompt)
	if err != nil {
		return fmt.Errorf("error llamando a Ollama: %w", err)
	}

	latency := time.Since(start)
	if opts.JSONOutput {
		out := map[string]any{
			"query":    question,
			"response": answer,
			"sources":  results,
			"latency":  latency.String(),
		}
		b, err := json.MarshalIndent(out, "", "  ")
		if err != nil {
			return fmt.Errorf("error serializando JSON: %w", err)
		}
		fmt.Println(string(b))
		return nil
	}

	fmt.Println("--- Respuesta ---")
	fmt.Println(answer)
	fmt.Println("\n--- Fuentes ---")
	for _, r := range results {
		fmt.Printf("- [%d] %s (%s) sim=%.4f\n", r.ID, r.Nombre, r.SKU, r.Sim)
	}
	fmt.Printf("\nLatencia total: %v\n", latency)
	return nil
}

func buildRAGPrompt(question string, results []SearchResult) string {
	var b strings.Builder
	b.WriteString("Eres un asistente técnico. Responde en español basándote únicamente en el contexto recuperado.\n\nContexto de productos:\n")
	for _, r := range results {
		fmt.Fprintf(&b, "- ID: %d | SKU: %s | Nombre: %s | Categoría: %s | Marca: %s | Sim: %.4f\n",
			r.ID, r.SKU, r.Nombre, r.Categoria, r.Marca, r.Sim)
	}
	fmt.Fprintf(&b, "\nPregunta: %s\nRespuesta breve y citando SKU/nombre:", question)
	return b.String()
}
