package tray

import (
	"bytes"
	"encoding/binary"
	"image"
	"image/color"
	"image/png"
	"runtime"
)

// buildIconBytes generates a crisp 32x32 app icon in ICO format on Windows and PNG elsewhere.
func buildIconBytes() []byte {
	const size = 32
	img := image.NewNRGBA(image.Rect(0, 0, size, size))

	bg := color.NRGBA{R: 18, G: 24, B: 38, A: 255}
	accent := color.NRGBA{R: 56, G: 189, B: 248, A: 255}
	glow := color.NRGBA{R: 34, G: 197, B: 94, A: 255}

	for y := 0; y < size; y++ {
		for x := 0; x < size; x++ {
			// Rounded square background
			dx := minInt(x, size-1-x)
			dy := minInt(y, size-1-y)
			if dx+dy < 4 {
				continue
			}
			c := bg
			// Border ring
			if x == 2 || x == size-3 || y == 2 || y == size-3 {
				c = accent
			}
			// Simple stylized "L" + pulse dot for LlamaWatcher
			if (x >= 9 && x <= 12 && y >= 8 && y <= 23) || (x >= 9 && x <= 21 && y >= 20 && y <= 23) {
				c = accent
			}
			if (x-21)*(x-21)+(y-11)*(y-11) <= 9 {
				c = glow
			}
			img.SetNRGBA(x, y, c)
		}
	}

	var pngBuf bytes.Buffer
	_ = png.Encode(&pngBuf, img)
	if runtime.GOOS != "windows" {
		return pngBuf.Bytes()
	}

	// Wrap PNG inside a standard single-image ICO container (supported on Vista+).
	pngBytes := pngBuf.Bytes()
	var ico bytes.Buffer
	_ = binary.Write(&ico, binary.LittleEndian, uint16(0)) // reserved
	_ = binary.Write(&ico, binary.LittleEndian, uint16(1)) // type: icon
	_ = binary.Write(&ico, binary.LittleEndian, uint16(1)) // count: 1
	ico.WriteByte(size)                                    // width
	ico.WriteByte(size)                                    // height
	ico.WriteByte(0)                                       // color count
	ico.WriteByte(0)                                       // reserved
	_ = binary.Write(&ico, binary.LittleEndian, uint16(1)) // planes
	_ = binary.Write(&ico, binary.LittleEndian, uint16(32))
	_ = binary.Write(&ico, binary.LittleEndian, uint32(len(pngBytes)))
	_ = binary.Write(&ico, binary.LittleEndian, uint32(22)) // offset after 6 + 16 header
	ico.Write(pngBytes)
	return ico.Bytes()
}

func minInt(a, b int) int {
	if a < b {
		return a
	}
	return b
}
