#define F_CPU 11059200UL
#include <avr/io.h>
#include <util/delay.h>
#include "lcd.h"

// --- Software I2C on PA3 and PA7 ---
#define I2C_PORT PORTA
#define I2C_DDR  DDRA
#define I2C_PIN  PINA
#define SDA      PA3
#define SCL      PA7

#define LCD_BACKLIGHT 0x08
#define LCD_ENABLE    0x04
#define LCD_RS        0x01

uint8_t lcd_addr = 0x27; // Default PCF8574 address

static void i2c_delay(void) { _delay_us(5); }
static void SDA_high(void) { I2C_DDR &= ~(1 << SDA); I2C_PORT |= (1 << SDA); }
static void SDA_low(void)  { I2C_DDR |= (1 << SDA); I2C_PORT &= ~(1 << SDA); }
static void SCL_high(void) { I2C_DDR &= ~(1 << SCL); I2C_PORT |= (1 << SCL); }
static void SCL_low(void)  { I2C_DDR |= (1 << SCL); I2C_PORT &= ~(1 << SCL); }

static void i2c_start(void) {
    SDA_high(); SCL_high(); i2c_delay();
    SDA_low(); i2c_delay(); SCL_low();
}

static void i2c_stop(void) {
    SDA_low(); i2c_delay(); SCL_high(); i2c_delay();
    SDA_high(); i2c_delay();
}

static uint8_t i2c_write(uint8_t data) {
    for (uint8_t i = 0; i < 8; i++) {
        if (data & 0x80) SDA_high(); else SDA_low();
        i2c_delay(); SCL_high(); i2c_delay(); SCL_low(); i2c_delay();
        data <<= 1;
    }
    SDA_high(); i2c_delay(); SCL_high(); i2c_delay();
    uint8_t ack = !(I2C_PIN & (1 << SDA));
    SCL_low(); i2c_delay();
    return ack;
}

static void lcd_i2c_write(uint8_t data) {
    i2c_start();
    i2c_write((lcd_addr << 1) | 0);
    i2c_write(data | LCD_BACKLIGHT);
    i2c_stop();
}

static void lcd_pulse_enable(uint8_t data) {
    lcd_i2c_write(data | LCD_ENABLE);
    _delay_us(1);
    lcd_i2c_write(data & ~LCD_ENABLE);
    _delay_us(50);
}

static void lcd_send_nibble(uint8_t nibble, uint8_t mode) {
    uint8_t data = (nibble & 0xF0) | mode | LCD_BACKLIGHT;
    lcd_pulse_enable(data);
}

static void lcd_send_byte(uint8_t value, uint8_t mode) {
    lcd_send_nibble(value & 0xF0, mode);
    lcd_send_nibble((value << 4) & 0xF0, mode);
}

void lcd_clear(void) { lcd_send_byte(0x01, 0x00); _delay_ms(2); }
void lcd_goto(uint8_t row, uint8_t col) {
    if (row == 0) lcd_send_byte(0x80 + col, 0x00);
    else lcd_send_byte(0xC0 + col, 0x00);
}
void lcd_print(const char *str) {
    while (*str) lcd_send_byte(*str++, LCD_RS);
}

void lcd_init_custom(void) {
    SDA_high(); SCL_high(); _delay_ms(50);
    
    // Auto-detect PCF8574 vs PCF8574A
    lcd_addr = 0x27; 
    i2c_start();
    if (!i2c_write((0x27 << 1) | 0)) lcd_addr = 0x3F;
    i2c_stop();

    lcd_send_nibble(0x30, 0); _delay_ms(5);
    lcd_send_nibble(0x30, 0); _delay_us(150);
    lcd_send_nibble(0x30, 0); _delay_us(150);
    lcd_send_nibble(0x20, 0); // 4-bit mode
    lcd_send_byte(0x28, 0x00); // 2 lines
    lcd_send_byte(0x0C, 0x00); // Display ON
    lcd_send_byte(0x06, 0x00); // Entry mode
    lcd_clear();
}