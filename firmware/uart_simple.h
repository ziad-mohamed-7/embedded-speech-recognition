#ifndef UART_SIMPLE_H
#define UART_SIMPLE_H
#include <stdint.h>

void uart_init_simple(void); 
void uart_putc(char c);
void uart_puts(const char *s);
void uart_puts_P(const char *p);
void uart_put_i16(int16_t v);
void uart_put_u16(uint16_t v);
void uart_put_u32(uint32_t v);

// Declare the function that lives in uart_simple.c
void uart_nl(void);

#endif