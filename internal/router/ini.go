package router

import (
	"bufio"
	"strings"
)

// ParseModelsINI parses a llama.cpp models.ini preset file (e.g. [fast], [deep-coder])
// into alias -> config ID mappings. Each section maps its alias name either to explicit
// `config = <id>` / `config_id = <id>` when specified, or to the section name itself.
func ParseModelsINI(raw string) map[string]string {
	routes := map[string]string{}
	sc := bufio.NewScanner(strings.NewReader(raw))
	currentSection := ""

	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		if line == "" || strings.HasPrefix(line, "#") || strings.HasPrefix(line, ";") {
			continue
		}
		if strings.HasPrefix(line, "[") && strings.HasSuffix(line, "]") {
			sec := strings.TrimSpace(line[1 : len(line)-1])
			if sec != "" && sec != "*" {
				currentSection = sec
				if _, exists := routes[sec]; !exists {
					routes[sec] = sec
				}
			} else {
				currentSection = ""
			}
			continue
		}
		if currentSection == "" {
			continue
		}
		if eq := strings.IndexByte(line, '='); eq > 0 {
			k := strings.ToLower(strings.TrimSpace(line[:eq]))
			v := strings.Trim(strings.TrimSpace(line[eq+1:]), `"'`)
			if (k == "config" || k == "config_id" || k == "preset") && v != "" {
				routes[currentSection] = v
			}
		}
	}
	return routes
}
