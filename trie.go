package sentencepiece

import "encoding/binary"

// denseThreshold is the number of children above which a ByteTrie node switches
// from a sorted edge slice to a 256-entry lookup table. Only a small share of
// nodes (the root, UTF-8 lead bytes, common prefixes) is that wide, but every
// lookup starts there, so they get the fast representation.
const denseThreshold = 8

// ByteTrie is a byte-level trie used for vocabulary prefix matching during
// Viterbi tokenization. Each node branches on a single byte value (0-255),
// and terminal nodes store the vocabulary piece ID. The trie supports
// incremental byte-by-byte traversal via Traverse, matching the Darts-clone
// traverse() behavior used by the reference SentencePiece C++ implementation.
//
// A node stores its children in exactly one of two forms: a label-sorted slice
// while it has at most denseThreshold children, or a dense table above that.
// Vocabularies have hundreds of thousands of mostly single-child nodes, so a
// 2 KB table in every node would cost gigabytes.
type ByteTrie struct {
	edges    []trieEdge      // sorted by label; nil once dense is set
	dense    *[256]*ByteTrie // nil while the node is narrow
	pieceID  int             // -1 if not a terminal node
	hasValue bool            // true if this node represents a piece
}

// trieEdge is one labelled outgoing edge of a narrow ByteTrie node.
type trieEdge struct {
	label byte
	child *ByteTrie
}

// NewByteTrie creates a new empty ByteTrie with no children and pieceID -1
// (indicating a non-terminal node).
func NewByteTrie() *ByteTrie {
	return &ByteTrie{
		pieceID: -1,
	}
}

// child returns the child reached by label b, or nil if there is none.
func (t *ByteTrie) child(b byte) *ByteTrie {
	if t.dense != nil {
		return t.dense[b]
	}
	for i := range t.edges {
		if t.edges[i].label >= b {
			if t.edges[i].label == b {
				return t.edges[i].child
			}
			return nil
		}
	}
	return nil
}

// addChild links child under label b, which must not be present yet.
func (t *ByteTrie) addChild(b byte, child *ByteTrie) {
	if t.dense != nil {
		t.dense[b] = child
		return
	}

	if len(t.edges) == denseThreshold {
		t.dense = new([256]*ByteTrie)
		for _, e := range t.edges {
			t.dense[e.label] = e.child
		}
		t.dense[b] = child
		t.edges = nil
		return
	}

	// Allocate exactly one more slot: append would round capacity up, and
	// most nodes never get a second child.
	pos := 0
	for pos < len(t.edges) && t.edges[pos].label < b {
		pos++
	}
	edges := make([]trieEdge, len(t.edges)+1)
	copy(edges, t.edges[:pos])
	edges[pos] = trieEdge{label: b, child: child}
	copy(edges[pos+1:], t.edges[pos:])
	t.edges = edges
}

// Insert adds a piece (as byte sequence) to the trie.
func (t *ByteTrie) Insert(piece string, id int) {
	node := t
	for i := 0; i < len(piece); i++ {
		child := node.child(piece[i])
		if child == nil {
			child = NewByteTrie()
			node.addChild(piece[i], child)
		}
		node = child
	}
	node.pieceID = id
	node.hasValue = true
}

// Traverse advances one byte through the trie.
// nodePos should point to a *ByteTrie (stored externally as interface).
// Returns:
//
//	-2 if no transition exists
//	-1 if transition exists but not terminal
//	>= 0 the piece ID at this node
func (t *ByteTrie) Traverse(b byte) (*ByteTrie, int) {
	child := t.child(b)
	if child == nil {
		return nil, -2
	}
	if child.hasValue {
		return child, child.pieceID
	}
	return child, -1
}

// DartsDoubleArray implements the Darts-clone double-array trie data structure
// used by SentencePiece's precompiled charsmap for Unicode normalization. It
// stores NFKC and custom character mapping rules in a compact array of uint32
// units, enabling efficient CommonPrefixSearch over byte sequences.
type DartsDoubleArray struct {
	units []uint32
}

// NewDartsDoubleArray creates a new DartsDoubleArray from the raw binary trie
// data extracted from the precompiled charsmap. The data is interpreted as a
// sequence of little-endian uint32 values representing the double-array units.
func NewDartsDoubleArray(data []byte) *DartsDoubleArray {
	numUnits := len(data) / 4
	units := make([]uint32, numUnits)
	for i := 0; i < numUnits; i++ {
		units[i] = binary.LittleEndian.Uint32(data[i*4:])
	}
	return &DartsDoubleArray{units: units}
}

// dartsOffset extracts the offset from a Darts unit value.
// offset = (unit >> 10) << ((unit & 0x200) >> 6)
func dartsOffset(unit uint32) uint32 {
	return (unit >> 10) << ((unit & 0x200) >> 6)
}

// dartsHasLeaf returns whether this node has a leaf (terminal value).
func dartsHasLeaf(unit uint32) bool {
	return ((unit >> 8) & 1) == 1
}

// dartsValue extracts the value from a leaf unit.
func dartsValue(unit uint32) int {
	return int(unit & 0x7FFFFFFF)
}

// dartsLabel extracts the label (check byte) from a unit.
func dartsLabel(unit uint32) uint32 {
	return unit & ((1 << 31) | 0xFF)
}

// DartsMatch holds a single match result from CommonPrefixSearchBytes. Value
// is the offset into the normalized replacement table, and Length is the number
// of input bytes consumed by this match.
type DartsMatch struct {
	Value  int
	Length int
}

// CommonPrefixSearchBytes finds all prefix matches in the double-array trie for
// the given byte slice. It returns matches in order of increasing length,
// following the exact Darts-clone commonPrefixSearch algorithm. Each match
// contains the replacement table offset (Value) and the number of matched
// input bytes (Length). Returns nil if the trie is empty.
func (d *DartsDoubleArray) CommonPrefixSearchBytes(key []byte) []DartsMatch {
	var results []DartsMatch
	n := len(d.units)
	if n == 0 {
		return nil
	}

	// Start at root (position 0).
	nodePos := 0
	unit := d.units[nodePos]
	// XOR with root's offset.
	nodePos ^= int(dartsOffset(unit))

	for i := 0; i < len(key); i++ {
		b := uint32(key[i])

		// XOR with key byte.
		p := nodePos ^ int(b)
		if p < 0 || p >= n {
			break
		}

		unit = d.units[p]
		// Check label.
		if dartsLabel(unit) != b {
			break
		}

		// XOR with this unit's offset.
		nodePos = p ^ int(dartsOffset(unit))

		// Check for leaf.
		if dartsHasLeaf(unit) {
			if nodePos >= 0 && nodePos < n {
				value := dartsValue(d.units[nodePos])
				results = append(results, DartsMatch{Value: value, Length: i + 1})
			}
		}
	}

	return results
}
