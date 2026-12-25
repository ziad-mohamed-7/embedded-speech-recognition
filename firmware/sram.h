#ifndef SRAM_H
#define SRAM_H
#include <stdint.h>

void sram_init(void);
void sram_write(uint16_t addr, uint8_t data);
uint8_t sram_read(uint16_t addr);

#endif