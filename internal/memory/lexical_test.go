package memory

import (
	"testing"

	"github.com/futuretea/tea-memory/internal/store"
)

func TestRelatedTermsRefineLiteralMatches(t *testing.T) {
	for _, tc := range []struct{ query, related, unrelated string }{
		{"pipeline 取消", "pipeline cancellation", "pipeline history"},
		{"archive consolidation", "archive merge policy", "archive destination"},
		{"slow worker", "worker latency report", "worker crash report"},
		{"读取登录凭证", "读取认证信息和凭据", "读取配置文件"},
		{"网关 登录", "网关 认证", "网关 设置"},
		{"网关 密钥", "网关 凭据", "网关 设置"},
		{"service API token", "service apiKey", "service API documentation"},
	} {
		t.Run(tc.query, func(t *testing.T) {
			rows := []store.WordRow{
				{ID: "unrelated", Content: tc.unrelated},
				{ID: "related", Content: tc.related},
				{ID: "literal", Content: tc.query},
			}
			hits := rankByWords(textWords(tc.query), rows)
			if len(hits) != 3 || hits[0].id != "literal" || hits[1].id != "related" || hits[1].score <= hits[2].score {
				t.Fatalf("want literal > related > unrelated, got %v", hits)
			}
		})
	}
}

func TestRelatedTermsKeepExactMatchAheadAtScoreCap(t *testing.T) {
	rows := []store.WordRow{
		{ID: "related", Content: "支付服务 API token"},
		{ID: "exact", Content: "支付服务 API key"},
		{ID: "other", Content: "frontend lint"},
		{ID: "more", Content: "worker queue"},
	}
	for range 2 {
		hits := rankByWords(textWords("支付服务 API key"), rows)
		if len(hits) != 2 || hits[0].id != "exact" || hits[0].score != 1 || hits[1].score >= hits[0].score {
			t.Errorf("expected full match strictly ahead of related match, got %v", hits)
		}
		rows[0], rows[1] = rows[1], rows[0]
	}
}

func TestQuestionKeepsIdentifierParts(t *testing.T) {
	for _, name := range []string{"before_agent_start", "before-agent-start", "before.agent.start"} {
		rows := []store.WordRow{
			{ID: "exact", Content: name},
			{ID: "opposite", Content: "after_agent_start schedules work"},
			{ID: "other", Content: "work queue"},
		}
		hits := rankByWords(textWords("How does "+name+" work?"), rows)
		if len(hits) == 0 || hits[0].id != "exact" {
			t.Errorf("%s: expected matching hook first, got %v", name, hits)
		}
	}
}

func TestRelatedTermsCannotCreateHitsOrStack(t *testing.T) {
	rows := []store.WordRow{
		{ID: "no overlap", Content: "cancellation"},
		{ID: "plain", Content: "job status"},
		{ID: "once", Content: "job cancellation"},
		{ID: "repeated", Content: "job cancellation canceled 取消"},
		{ID: "literal", Content: "job cancel"},
		{ID: "both", Content: "job cancel cancellation"},
	}
	hits := rankByWords(textWords("job cancel"), rows)
	if len(hits) != 5 || hits[0].id != "literal" || hits[1].id != "both" || hits[0].score != hits[1].score ||
		hits[2].id != "once" || hits[3].id != "repeated" || hits[2].score != hits[3].score || hits[4].id != "plain" {
		t.Fatalf("unexpected candidate set, order or repeated credit: %v", hits)
	}
}

func TestAPIKeyAndTokenNeedSharedAPIContext(t *testing.T) {
	rows := []store.WordRow{
		{ID: "parser", Content: "parser token"},
		{ID: "plain", Content: "parser output"},
		{ID: "docs", Content: "API documentation"},
		{ID: "camel", Content: "apiKey"},
		{ID: "snake", Content: "API_KEY"},
		{ID: "space", Content: "API key"},
	}
	hits := rankByWords(textWords("API token"), rows)
	if len(hits) != 5 || hits[1].id != "camel" || hits[2].id != "snake" || hits[3].id != "space" ||
		hits[1].score != hits[2].score || hits[2].score != hits[3].score || hits[3].score <= hits[4].score {
		t.Fatalf("expected equivalent API key forms ahead of documentation: %v", hits)
	}
	for _, query := range []string{"parser key", "parser API key"} {
		var parser, plain float64
		for _, hit := range rankByWords(textWords(query), rows) {
			switch hit.id {
			case "parser":
				parser = hit.score
			case "plain":
				plain = hit.score
			}
		}
		if parser == 0 || parser != plain {
			t.Errorf("%q: parser token got credential credit: %v vs %v", query, parser, plain)
		}
	}
}

func TestLexicalQuestionProjectRanking(t *testing.T) {
	ctx := t.Context()
	svc := NewService(openTestDB(t), nil, nil)
	defer svc.Close()
	for _, item := range []store.CreateInput{
		{Content: "Run checks before rebuilding the workstation", ProjectID: "desktop"},
		{Content: "CI checks use a sandbox", ProjectID: "server"},
	} {
		if _, err := svc.Create(ctx, item); err != nil {
			t.Fatal(err)
		}
	}
	const question = "What checks should we run before release?"
	for _, tc := range []struct{ project, query, want string }{
		{"server", question, "server"},
		{"desktop", question, "desktop"},
		{"server", "run checks before rebuilding the workstation", "desktop"},
	} {
		record := false
		sr, err := svc.Search(ctx, SearchRequest{Query: tc.query, ProjectID: tc.project, Limit: 2, RecordAccess: &record})
		if err != nil {
			t.Fatal(err)
		}
		if !sr.ByWords || len(sr.Results) != 2 || sr.Results[0].ProjectID != tc.want {
			t.Errorf("%s query %q: want %s first, got %+v", tc.project, tc.query, tc.want, sr.Results)
		}
	}
}

func TestQuestionFramingDoesNotOverrideTheSubject(t *testing.T) {
	rows := []store.WordRow{
		{ID: "framing", Content: "run before deployment"},
		{ID: "subject", Content: "snapshot retention"},
	}
	for _, tc := range []struct{ query, want string }{
		{"How do we run snapshot checks before release?", "subject"},
		{"run before snapshot", "framing"},
		{"run", "framing"},
	} {
		if hits := rankByWords(textWords(tc.query), rows); len(hits) == 0 || hits[0].id != tc.want {
			t.Errorf("%q: want %s first, got %v", tc.query, tc.want, hits)
		}
	}
}
