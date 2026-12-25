#include "sram.h"
#include <avr/io.h>

#define WE_PIN PA1
#define OE_PIN PA2
// CE_PIN is hardwired to GND for the LCD hack.

static inline void tiny_delay(void) {
    __asm__ __volatile__("nop\n\tnop\n\t" ::: "memory");
}

void sram_init(void) {
    MCUCSR |= (1 << JTD); MCUCSR |= (1 << JTD);
    DDRA |= (1 << WE_PIN) | (1 << OE_PIN);
    PORTA |= (1 << WE_PIN) | (1 << OE_PIN);
    DDRB = 0xFF; 
    DDRD |= 0b01111100; 
}

void sram_write(uint16_t addr, uint8_t data) {
    // BUG 5 FIX: Explicitly disable Output Enable so SRAM doesn't fight the bus
    PORTA |= (1 << OE_PIN); 

    PORTB = (uint8_t)(addr & 0xFF);
    uint8_t addr_high = (addr >> 8) & 0x1F; 
    PORTD = (PORTD & 0x83) | (addr_high << 2);
    
    DDRC = 0xFF;
    PORTC = data;
    
    PORTA &= ~(1 << WE_PIN);
    tiny_delay();
    PORTA |= (1 << WE_PIN);

    // BUG 4 FIX: Release PORTC immediately after write
    DDRC = 0x00;
    PORTC = 0x00;
}

uint8_t sram_read(uint16_t addr) {
    PORTB = (uint8_t)(addr & 0xFF); 
    uint8_t addr_high = (addr >> 8) & 0x1F; 
    PORTD = (PORTD & 0x83) | (addr_high << 2);
    
    DDRC = 0x00;
    PORTC = 0x00;
    
    PORTA &= ~(1 << OE_PIN);
    tiny_delay();
    uint8_t data = PINC;
    PORTA |= (1 << OE_PIN);
    
    return data;
}