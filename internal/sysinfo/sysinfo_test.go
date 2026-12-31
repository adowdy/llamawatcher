package sysinfo

import "testing"

func TestQuerySysInfo(t *testing.T) {
	s1 := Query()
	if !s1.Available {
		t.Fatalf("expected sysinfo Available=true, err=%s", s1.Error)
	}
	if s1.CPUCount <= 0 || s1.PhysicalCores <= 0 || s1.PhysicalCores > s1.CPUCount || s1.MemTotalMiB == 0 {
		t.Fatalf("expected positive CPUCount, PhysicalCores, and MemTotalMiB, got %+v", s1)
	}
	s2 := Query()
	if s2.CPUPercent < 0 || s2.CPUPercent > 100 {
		t.Fatalf("unexpected CPUPercent %.1f", s2.CPUPercent)
	}
}
