package main

import (
	"bytes"
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"log"
	"net/http"
	"os"
	"strconv"
	"strings"
	"time"

	"github.com/jackc/pgx/v5/pgxpool"
)

// AppContext encapsula las dependencias y configuración (DI)
type AppContext struct {
	Pool       *pgxpool.Pool
	HTTPClient *http.Client
	PyBaseURL  string
	OllamaURL  string
	ModelEmbed string
	ModelGen   string
}

func NewAppContext() (*AppContext, error) {
	dsn := strings.TrimSpace(os.Getenv("POSTGRES_SQL_API"))
	if dsn == "" {
		return nil, fmt.Errorf("POSTGRES_SQL_API environment variable is not set")
	}

	ctx := context.Background()
	pool, err := pgxpool.New(ctx, dsn)
	if err != nil {
		return nil, fmt.Errorf("unable to create connection pool: %w", err)
	}

	return &AppContext{
		Pool:       pool,
		HTTPClient: &http.Client{Timeout: 60 * time.Second},
		PyBaseURL:  normalizeBaseURL(getEnv("PYTHON_ANALYZE_URL", "http://127.0.0.1:8090"), "http://127.0.0.1:8090"),
		OllamaURL:  getEnv("OLLAMA_URL", getEnv("OLLAMA_HOST", "http://127.0.0.1:11434")),
		ModelEmbed: getEnv("EMBED_MODEL", "nomic-embed-text"),
		ModelGen:   getEnv("OLLAMA_GEN_MODEL", "qwen2.5-coder:1.5b"),
	}, nil
}

func (a *AppContext) Close() {
	a.Pool.Close()
}

// Helpers
func formatVectorLiteral(v []float64) string {
	var b strings.Builder
	b.Grow(len(v)*10 + 2)
	b.WriteByte('[')
	for i, x := range v {
		if i > 0 {
			b.WriteByte(',')
		}
		fmt.Fprintf(&b, "%g", float32(x))
	}
	b.WriteByte(']')
	return b.String()
}

func resolveProductoID(raw any, sku string, skuToID map[string]int) (int, bool) {
	switch v := raw.(type) {
	case float64:
		return int(v), true
	case int:
		return v, true
	case int64:
		return int(v), true
	case string:
		if id, err := strconv.Atoi(strings.TrimSpace(v)); err == nil {
			return id, true
		}
		if id, ok := skuToID[v]; ok {
			return id, true
		}
	}
	if sku != "" {
		if id, ok := skuToID[sku]; ok {
			return id, true
		}
	}
	return 0, false
}

func normalizeBaseURL(raw, fallback string) string {
	u := strings.TrimSpace(raw)
	if u == "" {
		u = fallback
	}
	u = strings.TrimRight(u, "/")
	return strings.TrimSuffix(u, "/analyze")
}

func getEnv(key, fallback string) string {
	if value, ok := os.LookupEnv(key); ok && strings.TrimSpace(value) != "" {
		return strings.TrimSpace(value)
	}
	return fallback
}

func SearchVector(
	ctx context.Context,
	pool *pgxpool.Pool,
	client *http.Client,
	pyURLBase, model, query string,
	limit int,
) ([]SearchResult, error) {
	if limit <= 0 {
		limit = 5
	}

	payload := AnalyzeRequest{
		Model: model,
		Items: []ProductoInput{
			{ID: "QUERY", SKU: "QUERY", Nombre: query, Descripcion: query},
		},
	}
	body, err := json.Marshal(payload)
	if err != nil {
		return nil, err
	}

	endpoint := normalizeBaseURL(pyURLBase, "http://127.0.0.1:8090") + "/analyze"
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, endpoint, bytes.NewReader(body))
	if err != nil {
		return nil, err
	}
	req.Header.Set("Content-Type", "application/json")

	resp, err := client.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()

	respBody, err := io.ReadAll(resp.Body)
	if err != nil {
		return nil, err
	}
	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("POST %s devolvió HTTP %d: %s", endpoint, resp.StatusCode, string(respBody))
	}

	var res AnalyzeResponse
	if err := json.Unmarshal(respBody, &res); err != nil {
		return nil, err
	}
	if !res.OK {
		return nil, fmt.Errorf("python service error: %s", res.Error)
	}
	if len(res.Results) == 0 || len(res.Results[0].Embedding) != 768 {
		return nil, fmt.Errorf("embedding de consulta inválido")
	}

	vecLiteral := formatVectorLiteral(res.Results[0].Embedding)
	rows, err := pool.Query(ctx, `
		SELECT
			p.id,
			COALESCE(p.sku, ''),
			p.nombre,
			COALESCE(p.categoria, ''),
			COALESCE(p.marca, ''),
			1 - (pe.embedding <=> $1::vector) AS cosine_similarity
		FROM producto_embeddings pe
		JOIN productos p ON p.id = pe.producto_id
		WHERE pe.modelo = $2
		ORDER BY pe.embedding <=> $1::vector
		LIMIT $3
	`, vecLiteral, model, limit)
	if err != nil {
		return nil, err
	}
	defer rows.Close()

	var out []SearchResult
	for rows.Next() {
		var r SearchResult
		if err := rows.Scan(&r.ID, &r.SKU, &r.Nombre, &r.Categoria, &r.Marca, &r.Sim); err != nil {
			return nil, err
		}
		out = append(out, r)
	}
	return out, rows.Err()
}

func main() {
	search := flag.String("search", "", "Búsqueda vectorial directa en Neon (similitud coseno)")
	ask := flag.String("ask", "", "Pregunta RAG por terminal (recupera contexto + responde con Ollama)")
	queryAlias := flag.String("query", "", "Alias de -ask")
	limit := flag.Int("limit", 5, "Top-k resultados vectoriales")
	batchSize := flag.Int("batch-size", 10, "Tamaño del lote para enviar a server.py")
	jsonOutput := flag.Bool("json", false, "Salida JSON en modo -ask/-query")
	flag.Parse()

	if *batchSize <= 0 {
		log.Fatalf("batch-size debe ser > 0, recibido: %d", *batchSize)
	}

	app, err := NewAppContext()
	if err != nil {
		log.Fatal(err)
	}
	defer app.Close()

	ctx := context.Background()

	question := strings.TrimSpace(*ask)
	if question == "" {
		question = strings.TrimSpace(*queryAlias)
	}

	if question != "" {
		err := RunCLIQuery(ctx, app.Pool, RAGOptions{
			Query:      question,
			Limit:      *limit,
			ModelEmbed: app.ModelEmbed,
			ModelGen:   app.ModelGen,
			PyBaseURL:  app.PyBaseURL,
			OllamaURL:  app.OllamaURL,
			JSONOutput: *jsonOutput,
		})
		if err != nil {
			log.Fatal(err)
		}
		return
	}

	if strings.TrimSpace(*search) != "" {
		results, err := SearchVector(ctx, app.Pool, app.HTTPClient, app.PyBaseURL, app.ModelEmbed, strings.TrimSpace(*search), *limit)
		if err != nil {
			log.Fatalf("vector search error: %v", err)
		}
		fmt.Printf("Resultados para %q:\n", strings.TrimSpace(*search))
		for _, r := range results {
			fmt.Printf("- [%d] %s (%s | %s) sim=%.4f\n", r.ID, r.Nombre, r.Categoria, r.Marca, r.Sim)
		}
		return
	}

	// Modo 3: Ingesta idempotente por lotes
	rows, err := app.Pool.Query(ctx, `
		SELECT id, COALESCE(sku, ''), nombre, COALESCE(categoria, ''), COALESCE(marca, ''), COALESCE(descripcion, '')
		FROM productos
		ORDER BY id
	`)
	if err != nil {
		log.Fatalf("query error: %v", err)
	}
	defer rows.Close()

	var productos []Producto
	skuToID := make(map[string]int)
	for rows.Next() {
		var p Producto
		if err := rows.Scan(&p.ID, &p.SKU, &p.Nombre, &p.Categoria, &p.Marca, &p.Descripcion); err != nil {
			log.Fatalf("scan error: %v", err)
		}
		productos = append(productos, p)
		if p.SKU != "" {
			skuToID[p.SKU] = p.ID
		}
	}
	if err := rows.Err(); err != nil {
		log.Fatalf("rows error: %v", err)
	}

	for i := 0; i < len(productos); i += *batchSize {
		end := i + *batchSize
		if end > len(productos) {
			end = len(productos)
		}
		batch := productos[i:end]

		result, err := SendToPythonAnalyze(ctx, app.PyBaseURL, app.ModelEmbed, batch)
		if err != nil {
			log.Printf("error calling python service (batch %d:%d): %v", i, end, err)
			continue
		}

		for _, res := range result.Results {
			if len(res.Embedding) != 768 {
				log.Printf("invalid dimension for product %v: %d", res.ProductoID, len(res.Embedding))
				continue
			}
			productoID, ok := resolveProductoID(res.ProductoID, res.SKU, skuToID)
			if !ok {
				log.Printf("unable to resolve producto_id for result sku=%q raw=%v", res.SKU, res.ProductoID)
				continue
			}
			modelo := strings.TrimSpace(res.Modelo)
			if modelo == "" {
				modelo = app.ModelEmbed
			}

			_, err := app.Pool.Exec(ctx, `
				INSERT INTO producto_embeddings (producto_id, modelo, content_hash, texto_fuente, embedding)
				VALUES ($1, $2, $3, $4, $5::vector)
				ON CONFLICT (producto_id, modelo)
				DO UPDATE SET
					content_hash = EXCLUDED.content_hash,
					texto_fuente = EXCLUDED.texto_fuente,
					embedding = EXCLUDED.embedding
				WHERE producto_embeddings.content_hash IS DISTINCT FROM EXCLUDED.content_hash
			`, productoID, modelo, res.ContentHash, res.TextoFuente, formatVectorLiteral(res.Embedding))
			if err != nil {
				log.Printf("upsert error for product %d: %v", productoID, err)
				continue
			}
		}
	}

	var total, existentes, faltantes int
	err = app.Pool.QueryRow(ctx, `
		SELECT
			COUNT(p.id)::int AS total,
			COUNT(pe.producto_id)::int AS existentes,
			(COUNT(p.id) - COUNT(pe.producto_id))::int AS faltantes
		FROM productos p
		LEFT JOIN producto_embeddings pe
			ON pe.producto_id = p.id
		   AND pe.modelo = $1
	`, app.ModelEmbed).Scan(&total, &existentes, &faltantes)
	if err != nil {
		log.Fatalf("coverage query error: %v", err)
	}

	fmt.Printf("total: %d | existentes: %d | faltantes: %d\n", total, existentes, faltantes)
}
