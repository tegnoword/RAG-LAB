package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strings"
	"time"
)

// Tipos compartidos
type Producto struct {
	ID          int    `json:"id"`
	SKU         string `json:"sku"`
	Nombre      string `json:"nombre"`
	Categoria   string `json:"categoria"`
	Marca       string `json:"marca"`
	Descripcion string `json:"descripcion"`
}

type SearchResult struct {
	ID        int     `json:"id"`
	SKU       string  `json:"sku"`
	Nombre    string  `json:"nombre"`
	Categoria string  `json:"categoria"`
	Marca     string  `json:"marca"`
	Sim       float64 `json:"sim"`
}

// ProductoInput es el formato que espera el servicio Python /analyze.
// Se usa SKU como "id" porque la tabla de productos no expone un id numérico.
type ProductoInput struct {
	ID          string `json:"id"`
	SKU         string `json:"sku"`
	Nombre      string `json:"nombre"`
	Categoria   string `json:"categoria"`
	Marca       string `json:"marca"`
	Descripcion string `json:"descripcion"`
}

// AnalyzeRequest es el cuerpo que se envía a POST /analyze.
type AnalyzeRequest struct {
	Model string          `json:"model"`
	Items []ProductoInput `json:"items"`
}

// AnalyzeResult es un resultado individual devuelto por /analyze.
type AnalyzeResult struct {
	ProductoID  any       `json:"producto_id"`
	SKU         string    `json:"sku"`
	Modelo      string    `json:"modelo"`
	ContentHash string    `json:"content_hash"`
	TextoFuente string    `json:"texto_fuente"`
	Embedding   []float64 `json:"embedding"`
	Dimension   int       `json:"dimension"`
}

// AnalyzeResponse es la respuesta completa de POST /analyze.
type AnalyzeResponse struct {
	OK      bool            `json:"ok"`
	Model   string          `json:"model"`
	Total   int             `json:"total"`
	Results []AnalyzeResult `json:"results"`
	Error   string          `json:"error,omitempty"`
}

// ProductosResponse es la respuesta de GET /productos del go-service.
type ProductosResponse struct {
	OK    bool       `json:"ok"`
	Total int        `json:"total"`
	Rows  []Producto `json:"rows"`
	Error string     `json:"error,omitempty"`
}

// OllamaRequest representa el payload para /api/generate.
type OllamaRequest struct {
	Model  string `json:"model"`
	Prompt string `json:"prompt"`
	Stream bool   `json:"stream"`
}

// OllamaResponse representa la respuesta de /api/generate.
type OllamaResponse struct {
	Response string `json:"response"`
}

// FetchProductsGET obtiene la lista de productos desde el endpoint HTTP.
// Valida que la URL no esté vacía y que el código de estado sea 200.
func FetchProductsGET(ctx context.Context, endpointURL string) ([]Producto, error) {
	if strings.TrimSpace(endpointURL) == "" {
		return nil, errors.New("endpointURL no puede estar vacío")
	}

	req, err := http.NewRequestWithContext(ctx, http.MethodGet, endpointURL, nil)
	if err != nil {
		return nil, fmt.Errorf("creando request GET: %w", err)
	}
	req.Header.Set("Accept", "application/json")

	client := &http.Client{Timeout: 30 * time.Second}
	resp, err := client.Do(req)
	if err != nil {
		return nil, fmt.Errorf("ejecutando GET %s: %w", endpointURL, err)
	}
	defer resp.Body.Close()

	body, err := io.ReadAll(resp.Body)
	if err != nil {
		return nil, fmt.Errorf("leyendo respuesta de %s: %w", endpointURL, err)
	}

	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("GET %s devolvió HTTP %d: %s", endpointURL, resp.StatusCode, string(body))
	}

	var parsed ProductosResponse
	if err := json.Unmarshal(body, &parsed); err != nil {
		return nil, fmt.Errorf("decodificando JSON de %s: %w", endpointURL, err)
	}

	if !parsed.OK {
		return nil, fmt.Errorf("respuesta no OK de %s: %s", endpointURL, parsed.Error)
	}

	return parsed.Rows, nil
}

// SendToPythonAnalyze envía los productos al servicio Python /analyze y
// devuelve los embeddings calculados.
func SendToPythonAnalyze(ctx context.Context, pyURL, model string, productos []Producto) (*AnalyzeResponse, error) {
	if strings.TrimSpace(pyURL) == "" {
		return nil, errors.New("pyURL no puede estar vacío")
	}
	if len(productos) == 0 {
		return nil, errors.New("la lista de productos está vacía")
	}

	items := make([]ProductoInput, 0, len(productos))
	for _, p := range productos {
		items = append(items, ProductoInput{
			ID:          p.SKU,
			SKU:         p.SKU,
			Nombre:      p.Nombre,
			Categoria:   p.Categoria,
			Marca:       p.Marca,
			Descripcion: p.Descripcion,
		})
	}

	payload := AnalyzeRequest{
		Model: model,
		Items: items,
	}

	body, err := json.Marshal(payload)
	if err != nil {
		return nil, fmt.Errorf("serializando payload: %w", err)
	}

	url := strings.TrimRight(pyURL, "/") + "/analyze"
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, url, bytes.NewReader(body))
	if err != nil {
		return nil, fmt.Errorf("creando request POST: %w", err)
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Accept", "application/json")

	client := &http.Client{Timeout: 120 * time.Second}
	resp, err := client.Do(req)
	if err != nil {
		return nil, fmt.Errorf("ejecutando POST %s: %w", url, err)
	}
	defer resp.Body.Close()

	respBody, err := io.ReadAll(resp.Body)
	if err != nil {
		return nil, fmt.Errorf("leyendo respuesta de %s: %w", url, err)
	}

	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("POST %s devolvió HTTP %d: %s", url, resp.StatusCode, string(respBody))
	}

	var parsed AnalyzeResponse
	if err := json.Unmarshal(respBody, &parsed); err != nil {
		return nil, fmt.Errorf("decodificando JSON de %s: %w", url, err)
	}

	if !parsed.OK {
		return nil, fmt.Errorf("respuesta no OK de %s: %s", url, parsed.Error)
	}

	return &parsed, nil
}

// CallOllama envía un prompt al servicio de Ollama.
func CallOllama(ctx context.Context, ollamaURL, model, prompt string) (string, error) {
	url := strings.TrimRight(ollamaURL, "/") + "/api/generate"
	payload := OllamaRequest{
		Model:  model,
		Prompt: prompt,
		Stream: false,
	}

	body, err := json.Marshal(payload)
	if err != nil {
		return "", fmt.Errorf("serializando payload ollama: %w", err)
	}

	req, err := http.NewRequestWithContext(ctx, http.MethodPost, url, bytes.NewReader(body))
	if err != nil {
		return "", fmt.Errorf("creando request ollama: %w", err)
	}
	req.Header.Set("Content-Type", "application/json")

	client := &http.Client{Timeout: 60 * time.Second}
	resp, err := client.Do(req)
	if err != nil {
		return "", fmt.Errorf("ejecutando ollama: %w", err)
	}
	defer resp.Body.Close()

	respBody, err := io.ReadAll(resp.Body)
	if err != nil {
		return "", fmt.Errorf("leyendo respuesta ollama: %w", err)
	}

	if resp.StatusCode != http.StatusOK {
		return "", fmt.Errorf("ollama devolvió HTTP %d: %s", resp.StatusCode, string(respBody))
	}

	var result OllamaResponse

	if err := json.Unmarshal(respBody, &result); err != nil {
		return "", fmt.Errorf("decodificando JSON ollama: %w", err)
	}

	return result.Response, nil
}
