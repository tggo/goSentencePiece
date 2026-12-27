package sentencepiece

import (
	"math/rand"
	"strings"
	"testing"
)

// lookup walks the trie along key and returns the last Traverse result.
func lookup(trie *ByteTrie, key string) int {
	node, ret := trie, -1
	for i := 0; i < len(key); i++ {
		node, ret = node.Traverse(key[i])
		if ret == -2 {
			return -2
		}
	}
	return ret
}

// A node must behave the same as a slice, at the switch to a dense table, and
// as a dense table, whatever order the labels arrive in.
func TestByteTrie_NodeWidths(t *testing.T) {
	rng := rand.New(rand.NewSource(1))
	for _, width := range []int{0, 1, 2, denseThreshold - 1, denseThreshold, denseThreshold + 1, 256} {
		labels := rng.Perm(256)
		trie := NewByteTrie()
		for id, label := range labels[:width] {
			trie.Insert(string([]byte{byte(label)}), id)
		}

		if gotDense := trie.dense != nil; gotDense != (width > denseThreshold) {
			t.Errorf("width %d: dense = %v", width, gotDense)
		}
		for id, label := range labels {
			want := id
			if id >= width {
				want = -2
			}
			if _, got := trie.Traverse(byte(label)); got != want {
				t.Errorf("width %d: Traverse(%d) = %d, want %d", width, label, got, want)
			}
		}
	}
}

// Compare the trie with a plain map on random keys over a small alphabet, so
// that keys share prefixes and get overwritten.
func TestByteTrie_MatchesMap(t *testing.T) {
	rng := rand.New(rand.NewSource(2))
	randomKey := func() string {
		key := make([]byte, 1+rng.Intn(4))
		for i := range key {
			key[i] = byte(rng.Intn(12) * 23)
		}
		return string(key)
	}

	trie := NewByteTrie()
	want := map[string]int{}
	prefixes := map[string]bool{}
	for id := 0; id < 5000; id++ {
		key := randomKey()
		trie.Insert(key, id)
		want[key] = id
		for i := 1; i <= len(key); i++ {
			prefixes[key[:i]] = true
		}
	}

	for i := 0; i < 20000; i++ {
		key := randomKey()
		expected := -2
		if id, ok := want[key]; ok {
			expected = id
		} else if prefixes[key] {
			expected = -1
		}
		if got := lookup(trie, key); got != expected {
			t.Fatalf("lookup(%q) = %d, want %d", key, got, expected)
		}
	}
}

func TestBuildModelTrie_IndexesOnlyWhatEncoderNeeds(t *testing.T) {
	pieces := []Piece{
		{Piece: "normal", Type: PieceNormal},
		{Piece: "user", Type: PieceUserDefined},
		{Piece: "ctrl", Type: PieceControl},
	}
	tests := []struct {
		name       string
		modelType  ModelType
		wantNormal int
	}{
		{"unigram", ModelTypeUnigram, 0},
		{"bpe", ModelTypeBPE, -2},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			m := &Model{modelType: tt.modelType, pieces: pieces}
			buildModelTrie(m)
			if got := lookup(m.vocabTrie, "normal"); got != tt.wantNormal {
				t.Errorf("normal piece = %d, want %d", got, tt.wantNormal)
			}
			if got := lookup(m.vocabTrie, "user"); got != 1 {
				t.Errorf("user-defined piece = %d, want 1", got)
			}
			if got := lookup(m.vocabTrie, "ctrl"); got != -2 {
				t.Errorf("control piece = %d, want -2", got)
			}
		})
	}
}

func TestMergeConsecutiveUnk(t *testing.T) {
	const unk = 0
	e := &Encoder{model: &Model{unkID: unk}}
	in := []encodedPiece{
		{unk, "a"}, {unk, "b"}, {5, "x"}, {5, "y"}, {unk, "c"}, {6, "z"}, {unk, "d"}, {unk, "e"}, {unk, "f"},
	}
	want := []encodedPiece{{unk, "ab"}, {5, "x"}, {5, "y"}, {unk, "c"}, {6, "z"}, {unk, "def"}}

	got := e.mergeConsecutiveUnk(in)
	if len(got) != len(want) {
		t.Fatalf("got %v, want %v", got, want)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Errorf("piece %d = %v, want %v", i, got[i], want[i])
		}
	}
}

// Joining piece by piece would allocate once per piece.
func TestMergeConsecutiveUnk_FewAllocations(t *testing.T) {
	e := &Encoder{model: &Model{unkID: 0}}
	pieces := make([]encodedPiece, 20000)
	for i := range pieces {
		pieces[i] = encodedPiece{id: 0, piece: "x"}
	}
	if allocs := testing.AllocsPerRun(5, func() { e.mergeConsecutiveUnk(pieces) }); allocs > 100 {
		t.Errorf("merging one UNK run took %.0f allocations", allocs)
	}
	if got := e.mergeConsecutiveUnk(pieces); len(got) != 1 || got[0].piece != strings.Repeat("x", len(pieces)) {
		t.Errorf("UNK run was not merged into one piece")
	}
}

func BenchmarkLoad(b *testing.B) {
	for _, name := range []string{"spm.model", "bpe.model"} {
		b.Run(name, func(b *testing.B) {
			b.ReportAllocs()
			for i := 0; i < b.N; i++ {
				if _, err := NewTokenizer("_testdata/" + name); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}
