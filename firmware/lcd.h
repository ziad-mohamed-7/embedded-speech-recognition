#ifndef LCD_H
#define LCD_H
#include <stdint.h>

void lcd_init_custom(void);
void lcd_clear(void);
void lcd_goto(uint8_t row, uint8_t col);
void lcd_print(const char *str);

#endif