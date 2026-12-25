#include "uart_simple.h"
#include "config.h"
#include <avr/io.h>

void uart_init_simple(void) {
    uint16_t ubrr = (uint16_t)((F_CPU / (16UL * UART_BAUD)) - 1UL);
    UBRRH = (uint8_t)(ubrr >> 8);
    UBRRL = (uint8_t)ubrr;
    UCSRB = (1 << TXEN) | (1 << RXEN);
    UCSRC = (1 << URSEL) | (1 << UCSZ1) | (1 << UCSZ0);
}

void uart_putc_raw(uint8_t b) {
    while (!(UCSRA & (1 << UDRE))) {}
    UDR = b;
}

void uart_putc(char c) {
    if (c == '\n') uart_putc('\r');
    uart_putc_raw((uint8_t)c);
}

void uart_puts(const char *s) {
    while (*s) uart_putc(*s++);
}

void uart_nl(void) { uart_putc('\n'); }

void uart_u32(uint32_t v) {
    char buf[11];
    uint8_t i = 0;
    if (v == 0) { uart_putc('0'); return; }
    while (v && i < sizeof(buf)) { buf[i++] = (char)('0' + (v % 10UL)); v /= 10UL; }
    while (i) uart_putc(buf[--i]);
}

void uart_u16(uint16_t v) { uart_u32(v); }
